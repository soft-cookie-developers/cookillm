#pragma once

// Decode attention over a key/value cache of any layout, for kernels whose cache layout is a
// Cache type (cuda/attention_f16kv.cu, cuda/kv_q4_0.cu). Included by one .cu each, so its kernels
// are each translation unit's own.

#include "core/cuda_backend.hpp"
#include "core/cuda_check.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "kernels/attention_f16kv.hpp"

#include <cstdint>
#include <string>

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

// The context of a decode row is split into kAttentionSplits ranges of positions, each taken by
// one CUDA block, and the blocks' partial softmax sums are merged by a second kernel. Its size
// is fixed rather than chosen from the position, which lives on the device: a recorded step then
// replays at any position.
constexpr int kSplits = static_cast<int>(kAttentionSplits);

// A partial result in the workspace: the largest score of the range, the sum of exp(score - max)
// and the weighted sum of values, head_dim floats. max is -inf for a range with no positions.
struct Partial {
  float* base;
  int dim;
  __device__ float& max() const { return base[0]; }
  __device__ float& total() const { return base[1]; }
  __device__ float* acc() const { return base + 2; }
};

__device__ inline Partial partial_at(float* workspace, std::int64_t row, int split, int dim) {
  return Partial{workspace + (row * kSplits + split) * (dim + 2), dim};
}

// Block (row, split) for row = token * heads + head. Warp w takes the positions w, w + kWarps, ...
// of the block's range with an online softmax of its own; lane l holds the values l + 32 m of the
// head, m < per_lane = head_dim / 32, in registers. The warps' results are merged into the block's
// partial result.
template <typename Cache, int per_lane>
__global__ void
attention_partial_kernel(float* workspace, const float* q, Cache k_cache, Cache v_cache,
                         const std::int32_t* slots, const std::int32_t* positions,
                         const std::int32_t* selected, const std::int32_t* counts,
                         int selected_width, std::int64_t slot_count, std::int64_t capacity,
                         int heads, int kv_heads, int dim, float scale) {
  __shared__ float warp_max[kWarps];
  __shared__ float warp_total[kWarps];
  __shared__ float warp_acc[kWarps][kMaxAttentionHeadDim];
  const std::int64_t row_index = blockIdx.x;
  const int split = blockIdx.y;
  const int t = static_cast<int>(row_index / heads);
  const int h = static_cast<int>(row_index % heads);
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const Partial result = partial_at(workspace, row_index, split, dim);
  const std::int32_t slot = slots[t];
  const std::int32_t pos = positions[t];
  if (slot < 0 || slot >= slot_count || pos < 0 || pos >= capacity) {
    return; // the merge writes NaN for the row
  }
  // The positions read: 0 to pos, or the row's selected positions.
  const std::int32_t* picks =
      selected != nullptr ? selected + static_cast<std::int64_t>(t) * selected_width : nullptr;
  const int length = picks != nullptr ? counts[t] : pos + 1;
  const int chunk = (length + kSplits - 1) / kSplits;
  const int begin = split * chunk;
  const int end = min(length, begin + chunk);

  const int kvh = h / (heads / kv_heads);
  const float* qh = q + row_index * dim;
  float qv[per_lane];
  float acc[per_lane];
#pragma unroll
  for (int m = 0; m < per_lane; ++m) {
    qv[m] = qh[lane + 32 * m];
    acc[m] = 0.0f;
  }
  float max = -INFINITY;
  float total = 0.0f;
  const std::int64_t first = static_cast<std::int64_t>(slot) * capacity;
  for (int k = begin + warp; k < end; k += kWarps) {
    const std::int64_t p = picks != nullptr ? picks[k] : k;
    const auto kp = k_cache.head(first + p, kvh);
    float dot = 0.0f;
#pragma unroll
    for (int m = 0; m < per_lane; ++m) {
      dot += qv[m] * k_cache.value(kp, lane + 32 * m);
    }
    const float score = warp_sum(dot) * scale;
    const float new_max = fmaxf(max, score);
    const float old_factor = expf(max - new_max);
    const float weight = expf(score - new_max);
    total = total * old_factor + weight;
    const auto vp = v_cache.head(first + p, kvh);
#pragma unroll
    for (int m = 0; m < per_lane; ++m) {
      acc[m] = acc[m] * old_factor + weight * v_cache.value(vp, lane + 32 * m);
    }
    max = new_max;
  }
  if (lane == 0) {
    warp_max[warp] = max;
    warp_total[warp] = total;
  }
#pragma unroll
  for (int m = 0; m < per_lane; ++m) {
    warp_acc[warp][lane + 32 * m] = acc[m];
  }
  __syncthreads();
  float block_max = -INFINITY;
  for (int w = 0; w < kWarps; ++w) {
    block_max = fmaxf(block_max, warp_max[w]);
  }
  if (threadIdx.x == 0) {
    result.max() = block_max;
  }
  if (block_max == -INFINITY) {
    return; // no positions in this range
  }
  if (threadIdx.x == 0) {
    float block_total = 0.0f;
    for (int w = 0; w < kWarps; ++w) {
      // A warp that saw no position holds max = -inf and contributes nothing.
      if (warp_max[w] != -INFINITY) {
        block_total += warp_total[w] * expf(warp_max[w] - block_max);
      }
    }
    result.total() = block_total;
  }
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float sum = 0.0f;
    for (int w = 0; w < kWarps; ++w) {
      if (warp_max[w] != -INFINITY) {
        sum += warp_acc[w][i] * expf(warp_max[w] - block_max);
      }
    }
    result.acc()[i] = sum;
  }
}

// One block per row: merges the row's kSplits partial results into the attention output.
__global__ void attention_merge_kernel(float* out, float* workspace, const std::int32_t* slots,
                                       const std::int32_t* positions, std::int64_t slot_count,
                                       std::int64_t capacity, int heads, int dim) {
  const std::int64_t row_index = blockIdx.x;
  const int t = static_cast<int>(row_index / heads);
  float* y = out + row_index * dim;
  const std::int32_t slot = slots[t];
  const std::int32_t pos = positions[t];
  if (slot < 0 || slot >= slot_count || pos < 0 || pos >= capacity) {
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
      y[i] = __int_as_float(0x7fc00000);
    }
    return;
  }
  float* parts = workspace;
  float row_max = -INFINITY;
  for (int s = 0; s < kSplits; ++s) {
    row_max = fmaxf(row_max, partial_at(parts, row_index, s, dim).max());
  }
  float row_total = 0.0f;
  for (int s = 0; s < kSplits; ++s) {
    const Partial part = partial_at(parts, row_index, s, dim);
    if (part.max() != -INFINITY) {
      row_total += part.total() * expf(part.max() - row_max);
    }
  }
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float sum = 0.0f;
    for (int s = 0; s < kSplits; ++s) {
      const Partial part = partial_at(parts, row_index, s, dim);
      if (part.max() != -INFINITY) {
        sum += part.acc()[i] * expf(part.max() - row_max);
      }
    }
    y[i] = sum / row_total;
  }
}

// Queues decode attention over `k_cache` and `v_cache` (see attention_f16kv.hpp for the
// arguments), whose heads are read through Cache: head(position row, kv head) addresses a head
// and value(head, i) reads value i of it, as a float.
template <typename Cache>
Status launch_attention_decode(CudaBackend& backend, const TensorView& out, const TensorView& q,
                               Cache k_cache, Cache v_cache, std::int64_t slot_count,
                               std::int64_t capacity, int kv_heads, const TensorView& slots,
                               const TensorView& positions, float scale,
                               const TensorView& workspace, const TensorView& selected,
                               const TensorView& counts, const char* kernel) {
  const std::int64_t rows = q.shape()[0] * q.shape()[1];
  if (rows == 0) {
    return Status::ok();
  }
  if (rows > 2147483647) {
    return Status(StatusCode::kInvalidArgument, std::string(kernel) + ": too many rows");
  }
  const int heads = static_cast<int>(q.shape()[1]);
  const int dim = static_cast<int>(q.shape()[2]);
  auto* parts = static_cast<float*>(workspace.data());
  const auto* slot_ids = static_cast<const std::int32_t*>(slots.data());
  const auto* pos = static_cast<const std::int32_t*>(positions.data());
  const dim3 grid(static_cast<unsigned>(rows), kSplits, 1);
  const bool has_selection = selected.rank() != 0;
  const auto launch_partial = [&](auto kernel_fn) {
    kernel_fn<<<grid, kWarps * 32, 0, backend.stream()>>>(
        parts, static_cast<const float*>(q.data()), k_cache, v_cache, slot_ids, pos,
        has_selection ? static_cast<const std::int32_t*>(selected.data()) : nullptr,
        has_selection ? static_cast<const std::int32_t*>(counts.data()) : nullptr,
        has_selection ? static_cast<int>(selected.shape()[1]) : 0, slot_count, capacity, heads,
        kv_heads, dim, scale);
  };
  switch (dim / 32) {
  case 1:
    launch_partial(attention_partial_kernel<Cache, 1>);
    break;
  case 2:
    launch_partial(attention_partial_kernel<Cache, 2>);
    break;
  case 3:
    launch_partial(attention_partial_kernel<Cache, 3>);
    break;
  case 4:
    launch_partial(attention_partial_kernel<Cache, 4>);
    break;
  case 5:
    launch_partial(attention_partial_kernel<Cache, 5>);
    break;
  case 6:
    launch_partial(attention_partial_kernel<Cache, 6>);
    break;
  case 7:
    launch_partial(attention_partial_kernel<Cache, 7>);
    break;
  default:
    static_assert(kMaxPerLane == 8, "one case per head size");
    launch_partial(attention_partial_kernel<Cache, 8>);
    break;
  }
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  attention_merge_kernel<<<static_cast<unsigned>(rows), dim, 0, backend.stream()>>>(
      static_cast<float*>(out.data()), parts, slot_ids, pos, slot_count, capacity, heads, dim);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace
} // namespace cookillm::cuda
