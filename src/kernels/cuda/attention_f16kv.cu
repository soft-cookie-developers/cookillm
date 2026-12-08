#include "core/cuda_check.hpp"
#include "kernels/attention_f16kv.hpp"
#include "kernels/cuda/attention_f16kv.hpp"

#include <cstdint>

#include <cuda_fp16.h>

namespace cookillm::cuda {
namespace {

constexpr int kWarps = 8;
constexpr int kMaxPerLane = static_cast<int>(kMaxAttentionHeadDim / 32);

__device__ inline float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

__global__ void write_kv_f16_kernel(__half* k_cache, __half* v_cache, const float* k,
                                    const float* v, const std::int32_t* slots,
                                    const std::int32_t* positions, std::int64_t slot_count,
                                    std::int64_t capacity, std::int64_t row, std::int64_t count) {
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t t = i / row;
    const std::int32_t slot = slots[t];
    const std::int32_t pos = positions[t];
    if (slot < 0 || slot >= slot_count || pos < 0 || pos >= capacity) {
      continue;
    }
    const std::int64_t at = (slot * capacity + pos) * row + i % row;
    k_cache[at] = __float2half_rn(k[i]);
    v_cache[at] = __float2half_rn(v[i]);
  }
}

// One block per (token, head). Warp w takes positions w, w + kWarps, ... with an online softmax
// of its own; lane l holds the values l + 32 m of the head. The warps' partial results are merged
// at the end.
__global__ void attention_decode_f16kv_kernel(float* out, const float* q, const __half* k_cache,
                                              const __half* v_cache, const std::int32_t* slots,
                                              const std::int32_t* positions,
                                              std::int64_t slot_count, std::int64_t capacity,
                                              int heads, int kv_heads, int dim, float scale) {
  __shared__ float warp_max[kWarps];
  __shared__ float warp_total[kWarps];
  __shared__ float warp_acc[kWarps][kMaxAttentionHeadDim];
  const int t = blockIdx.x / heads;
  const int h = blockIdx.x % heads;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int per_lane = dim / 32;
  float* y = out + static_cast<std::int64_t>(blockIdx.x) * dim;
  const std::int32_t slot = slots[t];
  const std::int32_t pos = positions[t];
  if (slot < 0 || slot >= slot_count || pos < 0 || pos >= capacity) {
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
      y[i] = __int_as_float(0x7fc00000);
    }
    return;
  }
  const int kvh = h / (heads / kv_heads);
  const float* qh = q + static_cast<std::int64_t>(blockIdx.x) * dim;
  float qv[kMaxPerLane];
  float acc[kMaxPerLane];
  for (int m = 0; m < per_lane; ++m) {
    qv[m] = qh[lane + 32 * m];
    acc[m] = 0.0f;
  }
  float max = -INFINITY;
  float total = 0.0f;
  const std::int64_t row = static_cast<std::int64_t>(kv_heads) * dim;
  const std::int64_t base = static_cast<std::int64_t>(slot) * capacity * row + kvh * dim;
  for (int p = warp; p <= pos; p += kWarps) {
    const __half* kp = k_cache + base + p * row;
    float dot = 0.0f;
    for (int m = 0; m < per_lane; ++m) {
      dot += qv[m] * __half2float(kp[lane + 32 * m]);
    }
    const float score = warp_sum(dot) * scale;
    const float new_max = fmaxf(max, score);
    const float old_factor = expf(max - new_max);
    const float weight = expf(score - new_max);
    total = total * old_factor + weight;
    const __half* vp = v_cache + base + p * row;
    for (int m = 0; m < per_lane; ++m) {
      acc[m] = acc[m] * old_factor + weight * __half2float(vp[lane + 32 * m]);
    }
    max = new_max;
  }
  if (lane == 0) {
    warp_max[warp] = max;
    warp_total[warp] = total;
  }
  for (int m = 0; m < per_lane; ++m) {
    warp_acc[warp][lane + 32 * m] = acc[m];
  }
  __syncthreads();
  float block_max = -INFINITY;
  for (int w = 0; w < kWarps; ++w) {
    block_max = fmaxf(block_max, warp_max[w]);
  }
  float block_total = 0.0f;
  for (int w = 0; w < kWarps; ++w) {
    // A warp that saw no position holds max = -inf and contributes nothing.
    if (warp_max[w] != -INFINITY) {
      block_total += warp_total[w] * expf(warp_max[w] - block_max);
    }
  }
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float sum = 0.0f;
    for (int w = 0; w < kWarps; ++w) {
      if (warp_max[w] != -INFINITY) {
        sum += warp_acc[w][i] * expf(warp_max[w] - block_max);
      }
    }
    y[i] = sum / block_total;
  }
}

} // namespace

Status write_kv_f16(CudaBackend& backend, const TensorView& k_cache, const TensorView& v_cache,
                    const TensorView& k, const TensorView& v, const TensorView& slots,
                    const TensorView& positions) {
  const std::int64_t count = k.numel();
  if (count == 0) {
    return Status::ok();
  }
  constexpr int kThreads = 256;
  const std::int64_t wanted = (count + kThreads - 1) / kThreads;
  write_kv_f16_kernel<<<static_cast<unsigned>(wanted < 65535 ? wanted : 65535), kThreads, 0,
                        backend.stream()>>>(
      static_cast<__half*>(k_cache.data()), static_cast<__half*>(v_cache.data()),
      static_cast<const float*>(k.data()), static_cast<const float*>(v.data()),
      static_cast<const std::int32_t*>(slots.data()),
      static_cast<const std::int32_t*>(positions.data()), k_cache.shape()[0], k_cache.shape()[1],
      k.shape()[1] * k.shape()[2], count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status attention_decode_f16kv(CudaBackend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k_cache, const TensorView& v_cache,
                              const TensorView& slots, const TensorView& positions, float scale) {
  const std::int64_t rows = q.shape()[0] * q.shape()[1];
  if (rows == 0) {
    return Status::ok();
  }
  if (rows > 2147483647) {
    return Status(StatusCode::kInvalidArgument, "attention_decode_f16kv: too many rows");
  }
  attention_decode_f16kv_kernel<<<static_cast<unsigned>(rows), kWarps * 32, 0, backend.stream()>>>(
      static_cast<float*>(out.data()), static_cast<const float*>(q.data()),
      static_cast<const __half*>(k_cache.data()), static_cast<const __half*>(v_cache.data()),
      static_cast<const std::int32_t*>(slots.data()),
      static_cast<const std::int32_t*>(positions.data()), k_cache.shape()[0], k_cache.shape()[1],
      static_cast<int>(q.shape()[1]), static_cast<int>(k_cache.shape()[2]),
      static_cast<int>(q.shape()[2]), scale);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
