#include "core/cuda_check.hpp"
#include "kernels/attention_f16kv.hpp"
#include "kernels/cuda/attention_decode.cuh"
#include "kernels/cuda/attention_f16kv.hpp"

#include <cstdint>

#include <cuda_fp16.h>

namespace cookillm::cuda {
namespace {

// Element i of the rows written is value i % dim of head (i / dim) % heads of token i / row; k and
// v are read through their token and head strides.
__global__ void write_kv_f16_kernel(__half* k_cache, __half* v_cache, const float* k,
                                    std::int64_t k_token_stride, std::int64_t k_head_stride,
                                    const float* v, std::int64_t v_token_stride,
                                    std::int64_t v_head_stride, const std::int32_t* slots,
                                    const std::int32_t* positions, std::int64_t slot_count,
                                    std::int64_t capacity, std::int64_t dim, std::int64_t row,
                                    std::int64_t count) {
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t t = i / row;
    const std::int32_t slot = slots[t];
    const std::int32_t pos = positions[t];
    if (slot < 0 || slot >= slot_count || pos < 0 || pos >= capacity) {
      continue;
    }
    const std::int64_t h = i % row / dim;
    const std::int64_t j = i % dim;
    const std::int64_t at = (slot * capacity + pos) * row + i % row;
    k_cache[at] = __float2half_rn(k[t * k_token_stride + h * k_head_stride + j]);
    v_cache[at] = __float2half_rn(v[t * v_token_stride + h * v_head_stride + j]);
  }
}

// An f16 cache [slots, capacity, kv_heads, dim].
struct F16Cache {
  const __half* data;
  int kv_heads;
  std::int64_t dim;
  __device__ const __half* head(std::int64_t row, int kvh) const {
    return data + (row * kv_heads + kvh) * dim;
  }
  __device__ float value(const __half* head, int i) const { return __half2float(head[i]); }
};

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
      static_cast<const float*>(k.data()), k.strides()[0], k.strides()[1],
      static_cast<const float*>(v.data()), v.strides()[0], v.strides()[1],
      static_cast<const std::int32_t*>(slots.data()),
      static_cast<const std::int32_t*>(positions.data()), k_cache.shape()[0], k_cache.shape()[1],
      k.shape()[2], k.shape()[1] * k.shape()[2], count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status attention_decode_f16kv(CudaBackend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k_cache, const TensorView& v_cache,
                              const TensorView& slots, const TensorView& positions, float scale,
                              const TensorView& workspace, const TensorView& selected,
                              const TensorView& counts) {
  const auto kv_heads = static_cast<int>(k_cache.shape()[2]);
  const std::int64_t dim = k_cache.shape()[3];
  return launch_attention_decode(
      backend, out, q, F16Cache{static_cast<const __half*>(k_cache.data()), kv_heads, dim},
      F16Cache{static_cast<const __half*>(v_cache.data()), kv_heads, dim}, k_cache.shape()[0],
      k_cache.shape()[1], kv_heads, slots, positions, scale, workspace, selected, counts,
      "attention_decode_f16kv");
}

} // namespace cookillm::cuda
