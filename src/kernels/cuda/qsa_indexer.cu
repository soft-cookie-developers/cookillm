#include "core/cuda_check.hpp"
#include "kernels/cuda/launch.hpp"
#include "kernels/cuda/qsa_indexer.hpp"
#include "kernels/cuda/rms_norm_row.cuh"
#include "kernels/cuda/rope_neox.cuh"

#include <algorithm>
#include <cstdint>
#include <cub/block/block_scan.cuh>
#include <string>

#include <cuda_fp16.h>

namespace cookillm::cuda {
namespace {

constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kLanes = 32;

__device__ inline bool valid_row(std::int32_t slot, std::int32_t position, std::int64_t slot_count,
                                 std::int64_t capacity) {
  return slot >= 0 && slot < slot_count && position >= 0 && position < capacity;
}

// Part 0 (raw key) or 1 (pooled key) of a cache row.
__device__ inline __half* cache_row(__half* cache, std::int64_t slot, std::int64_t position,
                                    int part, std::int64_t capacity, int dim) {
  return cache + ((slot * capacity + position) * 2 + part) * dim;
}

// One block per token, thread i on values i, i + blockDim.x, ... Writes the raw key and, when the
// token completes a block, pools the block into shared memory, norms and rotates it there and
// stores it in the token's row.
__global__ void qsa_write_keys_kernel(__half* cache, const float* keys, std::int64_t key_stride,
                                      const std::int32_t* slots, const std::int32_t* positions,
                                      std::int64_t slot_count, std::int64_t capacity, int dim,
                                      const float* norm, float eps, int ratio, int half_rotary,
                                      float theta_scale) {
  extern __shared__ float pooled[];
  const std::int64_t t = blockIdx.x;
  const std::int32_t slot = slots[t];
  const std::int32_t pos = positions[t];
  if (!valid_row(slot, pos, slot_count, capacity)) {
    return;
  }
  __half* raw = cache_row(cache, slot, pos, 0, capacity, dim);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    raw[i] = __float2half_rn(keys[t * key_stride + i]);
  }
  if ((pos + 1) % ratio != 0) {
    return;
  }
  // A member written by an earlier step is read from the cache. One this launch writes (this
  // token, or an earlier row of the same run) is read from `keys`, rounded as the cache holds it:
  // its block may not have stored it yet.
  const std::int32_t first = pos - ratio + 1;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float sum = 0.0f;
    for (int m = 0; m < ratio; ++m) {
      const std::int32_t p = first + m;
      const std::int64_t r = t - (pos - p);
      const bool in_launch = r >= 0 && slots[r] == slot && positions[r] == p;
      const float value = in_launch ? __half2float(__float2half_rn(keys[r * key_stride + i]))
                                    : __half2float(cache_row(cache, slot, p, 0, capacity, dim)[i]);
      sum = m == 0 ? value : sum + value;
    }
    pooled[i] = sum * (1.0f / static_cast<float>(ratio));
  }
  rms_norm_row(pooled, nullptr, 0, pooled, norm, dim, eps);
  __syncthreads();
  __half* out = cache_row(cache, slot, pos, 1, capacity, dim);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    if (i < half_rotary) {
      float x0 = pooled[i];
      float x1 = pooled[i + half_rotary];
      rope_neox_pair(x0, x1, static_cast<float>(first), i, theta_scale);
      out[i] = __float2half_rn(x0);
      out[i + half_rotary] = __float2half_rn(x1);
    } else if (i >= 2 * half_rotary) {
      out[i] = __float2half_rn(pooled[i]);
    }
  }
}

constexpr int kSelectThreads = 256;
// Score warps per CUDA block, and the most CUDA blocks per token: about three per SM of an RTX
// 3090.
constexpr int kScoreWarps = 8;
constexpr std::int64_t kScoreGrid = 256;
using BlockScan = cub::BlockScan<int, kSelectThreads>;

// The score of block b of the row, by warp: as lightning_indexer_kernel_vec computes it, lane l
// multiplies and adds values 4l to 4l + 3 of each head in order, the lanes' sums meet in an xor
// butterfly, and each head's rectified sum is added times the weight, head by head.
__device__ inline float block_score(const float* q, int heads, const __half* pooled, float weight,
                                    int lane) {
  const float k0 = __half2float(pooled[4 * lane]);
  const float k1 = __half2float(pooled[4 * lane + 1]);
  const float k2 = __half2float(pooled[4 * lane + 2]);
  const float k3 = __half2float(pooled[4 * lane + 3]);
  float score = 0.0f;
  for (int h = 0; h < heads; ++h) {
    const float* qh = q + h * kLanes * 4 + 4 * lane;
    float acc = 0.0f;
    acc = __fmaf_rn(qh[0], k0, acc);
    acc = __fmaf_rn(qh[1], k1, acc);
    acc = __fmaf_rn(qh[2], k2, acc);
    acc = __fmaf_rn(qh[3], k3, acc);
#pragma unroll
    for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
      acc += __shfl_xor_sync(kFullMask, acc, offset, kLanes);
    }
    const float sum = acc > 0.0f ? acc : 0.0f;
    score = __fmaf_rn(sum, weight, score);
  }
  return score;
}

// The scores of the complete blocks of each row that has more than `budget` of them, one warp per
// block, into the row's part of the workspace. The grid's y is the token; its x strides over the
// blocks, so a decode step's one token still spreads over the whole device.
__global__ void qsa_score_kernel(const float* q, const __half* cache, const std::int32_t* slots,
                                 const std::int32_t* positions, std::int64_t slot_count,
                                 std::int64_t capacity, int heads, int ratio, int budget,
                                 float weight, float* workspace) {
  const std::int64_t t = blockIdx.y;
  const std::int32_t slot = slots[t];
  const std::int32_t pos = positions[t];
  if (!valid_row(slot, pos, slot_count, capacity)) {
    return;
  }
  const int blocks = (pos + 1) / ratio;
  if (blocks <= budget) {
    return;
  }
  float* scores = workspace + t * (capacity / ratio);
  const int lane = threadIdx.x % kLanes;
  const int warps = blockDim.x / kLanes;
  const float* qt = q + t * heads * kLanes * 4;
  const int dim = kLanes * 4;
  for (int b = blockIdx.x * warps + threadIdx.x / kLanes; b < blocks; b += gridDim.x * warps) {
    const float score = block_score(
        qt, heads, cache + ((slot * capacity + b * ratio + ratio - 1) * 2 + 1) * dim, weight, lane);
    if (lane == 0) {
      scores[b] = score;
    }
  }
}

// One block per token. With at most `budget` complete blocks the row reads every position;
// otherwise a radix select over the scores qsa_score_kernel left (non-negative floats order as
// their bits do) finds the budget-th largest score, and the blocks above it, then the
// lowest-numbered blocks at it, are written in block order, then the tail.
__global__ void qsa_select_kernel(std::int32_t* selected, std::int32_t* counts,
                                  const std::int32_t* slots, const std::int32_t* positions,
                                  std::int64_t slot_count, std::int64_t capacity, int ratio,
                                  int budget, int width, const float* workspace) {
  __shared__ int histogram[256];
  __shared__ unsigned cut_bits;
  __shared__ int cut_needed;
  __shared__ typename BlockScan::TempStorage scan;
  const std::int64_t t = blockIdx.x;
  const std::int32_t slot = slots[t];
  const std::int32_t pos = positions[t];
  std::int32_t* row = selected + t * width;
  if (!valid_row(slot, pos, slot_count, capacity)) {
    if (threadIdx.x == 0) {
      counts[t] = 0;
    }
    return;
  }
  const int blocks = (pos + 1) / ratio;
  if (blocks <= budget) {
    for (int p = threadIdx.x; p <= pos; p += blockDim.x) {
      row[p] = p;
    }
    if (threadIdx.x == 0) {
      counts[t] = pos + 1;
    }
    return;
  }

  const float* scores = workspace + t * (capacity / ratio);

  // Radix select, eight bits at a time from the top: `needed` counts how many blocks at or below
  // the prefix found so far are still to be taken.
  unsigned prefix = 0;
  unsigned mask = 0;
  int needed = budget;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
      histogram[i] = 0;
    }
    __syncthreads();
    for (int b = threadIdx.x; b < blocks; b += blockDim.x) {
      const unsigned bits = __float_as_uint(scores[b]);
      if ((bits & mask) == prefix) {
        atomicAdd(&histogram[(bits >> shift) & 255u], 1);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int bin = 255;
      while (histogram[bin] < needed) {
        needed -= histogram[bin];
        --bin;
      }
      cut_bits = prefix | (static_cast<unsigned>(bin) << shift);
      cut_needed = needed;
    }
    __syncthreads();
    prefix = cut_bits;
    needed = cut_needed;
    mask |= 255u << shift;
    __syncthreads();
  }

  // The blocks above the cut, and the first `needed` at it, in block order.
  int written = 0;
  int ties_seen = 0;
  for (int base = 0; base < blocks; base += blockDim.x) {
    const int b = base + threadIdx.x;
    const unsigned bits = b < blocks ? __float_as_uint(scores[b]) : 0u;
    const bool above = b < blocks && bits > prefix;
    const bool at = b < blocks && bits == prefix;
    int tie_rank = 0;
    int ties_here = 0;
    BlockScan(scan).ExclusiveSum(at ? 1 : 0, tie_rank, ties_here);
    __syncthreads();
    const bool take = above || (at && ties_seen + tie_rank < needed);
    int slot_out = 0;
    int taken = 0;
    BlockScan(scan).ExclusiveSum(take ? 1 : 0, slot_out, taken);
    __syncthreads();
    if (take) {
      for (int m = 0; m < ratio; ++m) {
        row[(written + slot_out) * ratio + m] = b * ratio + m;
      }
    }
    written += taken;
    ties_seen += ties_here;
  }
  const int tail_start = blocks * ratio;
  for (int p = tail_start + threadIdx.x; p <= pos; p += blockDim.x) {
    row[written * ratio + (p - tail_start)] = p;
  }
  if (threadIdx.x == 0) {
    counts[t] = written * ratio + (pos + 1 - tail_start);
  }
}

} // namespace

Status qsa_write_keys(CudaBackend& backend, const TensorView& cache, const TensorView& keys,
                      const TensorView& slots, const TensorView& positions, const TensorView& norm,
                      float eps, int ratio, std::int64_t rotary_dim, float base) {
  const std::int64_t n = keys.shape()[0];
  const auto dim = static_cast<int>(keys.shape()[1]);
  if (n == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(n));
  qsa_write_keys_kernel<<<static_cast<unsigned>(n), rms_norm_threads(dim),
                          static_cast<std::size_t>(dim) * sizeof(float), backend.stream()>>>(
      static_cast<__half*>(cache.data()), static_cast<const float*>(keys.data()), keys.strides()[0],
      static_cast<const std::int32_t*>(slots.data()),
      static_cast<const std::int32_t*>(positions.data()), cache.shape()[0], cache.shape()[1], dim,
      static_cast<const float*>(norm.data()), eps, ratio, static_cast<int>(rotary_dim / 2),
      powf(base, -2.0f / static_cast<float>(rotary_dim)));
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status qsa_select(CudaBackend& backend, const TensorView& selected, const TensorView& counts,
                  const TensorView& q, const TensorView& cache, const TensorView& slots,
                  const TensorView& positions, int ratio, std::int64_t top_k, float weight,
                  const TensorView& workspace) {
  const std::int64_t n = q.shape()[0];
  if (n == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(n));
  if (n > 65535) {
    return Status(StatusCode::kInvalidArgument,
                  "qsa_select: " + std::to_string(n) + " rows, more than a grid's 65535");
  }
  const std::int64_t capacity = cache.shape()[1];
  const int budget = static_cast<int>(top_k / ratio);
  // Enough CUDA blocks of score warps to cover the device; each strides over the row's blocks.
  const std::int64_t score_blocks =
      std::min<std::int64_t>((capacity / ratio + kScoreWarps - 1) / kScoreWarps, kScoreGrid);
  if (capacity / ratio > budget && score_blocks > 0) {
    const dim3 grid(static_cast<unsigned>(score_blocks), static_cast<unsigned>(n));
    qsa_score_kernel<<<grid, kScoreWarps * kLanes, 0, backend.stream()>>>(
        static_cast<const float*>(q.data()), static_cast<const __half*>(cache.data()),
        static_cast<const std::int32_t*>(slots.data()),
        static_cast<const std::int32_t*>(positions.data()), cache.shape()[0], capacity,
        static_cast<int>(q.shape()[1]), ratio, budget, weight,
        static_cast<float*>(workspace.data()));
    COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  }
  qsa_select_kernel<<<static_cast<unsigned>(n), kSelectThreads, 0, backend.stream()>>>(
      static_cast<std::int32_t*>(selected.data()), static_cast<std::int32_t*>(counts.data()),
      static_cast<const std::int32_t*>(slots.data()),
      static_cast<const std::int32_t*>(positions.data()), cache.shape()[0], capacity, ratio, budget,
      static_cast<int>(selected.shape()[1]), static_cast<const float*>(workspace.data()));
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
