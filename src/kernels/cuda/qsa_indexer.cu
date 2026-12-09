#include "core/cuda_check.hpp"
#include "kernels/cuda/launch.hpp"
#include "kernels/cuda/q4_0_block.cuh"
#include "kernels/cuda/qsa_indexer.hpp"
#include "kernels/cuda/rms_norm_row.cuh"
#include "kernels/cuda/rope_neox.cuh"
#include "kernels/q4_0.hpp"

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

// The q4_0 cache (kernels/q4_0.hpp): a key of `dim` values is dim / 32 blocks, part 0 of a row
// the raw key and part 1 the pooled key. As llama.cpp does, the raw keys are all stored first and a
// block is pooled from its members as the cache holds them, so pooling is a second launch.
__device__ inline std::uint8_t* q4_key(std::uint8_t* cache, std::int64_t slot,
                                       std::int64_t position, int part, std::int64_t capacity,
                                       int dim) {
  return cache + ((slot * capacity + position) * 2 + part) * q4_0_bytes(dim);
}

// One block of `dim` threads per token; warp w rounds values 32 w to 32 w + 31 of the raw key.
__global__ void qsa_write_raw_q4_kernel(std::uint8_t* cache, const float* keys,
                                        std::int64_t key_stride, const std::int32_t* slots,
                                        const std::int32_t* positions, std::int64_t slot_count,
                                        std::int64_t capacity, int dim) {
  const std::int64_t t = blockIdx.x;
  const std::int32_t slot = slots[t];
  const std::int32_t pos = positions[t];
  if (!valid_row(slot, pos, slot_count, capacity)) {
    return;
  }
  quantize_q4_0_warp(keys[t * key_stride + threadIdx.x],
                     q4_key(cache, slot, pos, 0, capacity, dim) +
                         threadIdx.x / 32 * kQ4_0BlockBytes);
}

// One block of `dim` threads per token that completes a block of positions: pools the block's
// stored raw keys into shared memory, norms and rotates them there, and rounds the result into the
// token's pooled key.
__global__ void qsa_pool_q4_kernel(std::uint8_t* cache, const std::int32_t* slots,
                                   const std::int32_t* positions, std::int64_t slot_count,
                                   std::int64_t capacity, int dim, const float* norm, float eps,
                                   int ratio, int half_rotary, float theta_scale) {
  extern __shared__ float pooled[];
  const std::int64_t t = blockIdx.x;
  const std::int32_t slot = slots[t];
  const std::int32_t pos = positions[t];
  if (!valid_row(slot, pos, slot_count, capacity) || (pos + 1) % ratio != 0) {
    return;
  }
  const std::int32_t first = pos - ratio + 1;
  const int i = threadIdx.x;
  const int block = i / kQ4_0BlockValues;
  float sum = 0.0f;
  for (int m = 0; m < ratio; ++m) {
    const float value =
        q4_0_value(q4_key(cache, slot, first + m, 0, capacity, dim) + block * kQ4_0BlockBytes,
                   i % kQ4_0BlockValues);
    sum = m == 0 ? value : sum + value;
  }
  pooled[i] = sum * (1.0f / static_cast<float>(ratio));
  rms_norm_row(pooled, nullptr, 0, pooled, norm, dim, eps);
  __syncthreads();
  if (i < half_rotary) {
    float x0 = pooled[i];
    float x1 = pooled[i + half_rotary];
    rope_neox_pair(x0, x1, static_cast<float>(first), i, theta_scale);
    pooled[i] = x0;
    pooled[i + half_rotary] = x1;
  }
  __syncthreads();
  quantize_q4_0_warp(pooled[i],
                     q4_key(cache, slot, pos, 1, capacity, dim) + block * kQ4_0BlockBytes);
}

// The pooled keys the scoring reads, of kLanes * 4 values, by format. value(row, i) is value i of
// the pooled key at row slot * capacity + position.
struct F16Keys {
  const __half* data;
  __device__ float value(std::int64_t row, int i) const {
    return __half2float(data[(row * 2 + 1) * (kLanes * 4) + i]);
  }
};

struct Q4Keys {
  const std::uint8_t* data;
  static constexpr std::int64_t kKeyBytes = q4_0_bytes(kLanes * 4);
  __device__ float value(std::int64_t row, int i) const {
    return q4_0_value(data + (row * 2 + 1) * kKeyBytes + i / 32 * kQ4_0BlockBytes, i % 32);
  }
};

constexpr int kSelectThreads = 256;
// Score warps per CUDA block, and the most CUDA blocks per token: about three per SM of an RTX
// 3090.
constexpr int kScoreWarps = 8;
constexpr std::int64_t kScoreGrid = 256;
using BlockScan = cub::BlockScan<int, kSelectThreads>;

// The score of block b of the row, by warp: as lightning_indexer_kernel_vec computes it, lane l
// multiplies and adds values 4l to 4l + 3 of each head in order, the lanes' sums meet in an xor
// butterfly, and each head's rectified sum is added times the weight, head by head.
template <typename Keys>
__device__ inline float block_score(const float* q, int heads, Keys keys, std::int64_t row,
                                    float weight, int lane) {
  const float k0 = keys.value(row, 4 * lane);
  const float k1 = keys.value(row, 4 * lane + 1);
  const float k2 = keys.value(row, 4 * lane + 2);
  const float k3 = keys.value(row, 4 * lane + 3);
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

// The scores qsa_score_kernel computes, for many rows at once. Each CUDA block takes kRunKeys
// pooled keys, one per thread, and a group of kRunRows rows. A thread loads its key into registers
// once for each slot among the group's rows (a run's rows share one), and lane l of a warp scores
// key k0 + l, so a warp's stores are coalesced. A thread computes a key's score alone, with the
// same operations in the same order as block_score: the 32 partial sums lane l of block_score
// forms (four multiply-adds from zero over values 4l to 4l + 3), then the sums of the xor
// butterfly, which pairs l with l ^ 16, then l ^ 8 and so on (a sum of two floats does not depend
// on their order), so each score is bit for bit the one block_score gives.
constexpr int kRunKeys = 256;            // pooled keys per CUDA block, one per thread
constexpr int kRunRows = 64;             // rows per CUDA block
constexpr int kRunQueryFloats = 4096;    // the queries of the rows in shared memory at once
constexpr int kKeyPairs = 128 / 2;       // half2 pairs of a pooled key
constexpr std::int64_t kRunMinRows = 16; // fewer rows take qsa_score_kernel

// One level of the xor butterfly over the partial sums of 32 lanes, as lane l sees it: l and
// l + offset (l < offset) add their sums.
template <int Offset> __device__ inline void butterfly_level(float (&part)[kLanes]) {
#pragma unroll
  for (int l = 0; l < Offset; ++l) {
    part[l] = part[l] + part[l + Offset];
  }
}

// A pooled key in a thread's registers, as the format holds it: load(keys, row) reads it and
// at(i) gives value i.
struct F16Key {
  __half2 pairs[kKeyPairs];
  __device__ void load(F16Keys keys, std::int64_t row) {
    const auto* src = reinterpret_cast<const uint4*>(keys.data + (row * 2 + 1) * (kKeyPairs * 2));
#pragma unroll
    for (int i = 0; i < kKeyPairs / 4; ++i) {
      const uint4 v = src[i];
      pairs[4 * i] = *reinterpret_cast<const __half2*>(&v.x);
      pairs[4 * i + 1] = *reinterpret_cast<const __half2*>(&v.y);
      pairs[4 * i + 2] = *reinterpret_cast<const __half2*>(&v.z);
      pairs[4 * i + 3] = *reinterpret_cast<const __half2*>(&v.w);
    }
  }
  __device__ float at(int i) const {
    return i % 2 == 0 ? __low2float(pairs[i / 2]) : __high2float(pairs[i / 2]);
  }
};

struct Q4Key {
  float values[kKeyPairs * 2];
  __device__ void load(Q4Keys keys, std::int64_t row) {
#pragma unroll
    for (int i = 0; i < kKeyPairs * 2; ++i) {
      values[i] = keys.value(row, i);
    }
  }
  __device__ float at(int i) const { return values[i]; }
};

template <typename Keys> struct KeyOf;
template <> struct KeyOf<F16Keys> {
  using type = F16Key;
};
template <> struct KeyOf<Q4Keys> {
  using type = Q4Key;
};

template <typename Keys>
__global__ void __launch_bounds__(kRunKeys)
    qsa_score_rows_kernel(const float* q, Keys cache, const std::int32_t* slots,
                          const std::int32_t* positions, std::int64_t n, std::int64_t slot_count,
                          std::int64_t capacity, int heads, int ratio, int budget, float weight,
                          float* workspace) {
  __shared__ __align__(16) float queries[kRunQueryFloats];
  const std::int64_t first = static_cast<std::int64_t>(blockIdx.y) * kRunRows;
  const std::int64_t last = min(first + kRunRows, n);
  const int b = blockIdx.x * kRunKeys + threadIdx.x;
  const int dim = kLanes * 4;

  // This thread's key, of slot key_slot; a row of another slot loads its own in its place.
  typename KeyOf<Keys>::type key;
  std::int32_t key_slot = -1;
  const int rows_per_load = kRunQueryFloats / (heads * dim);
  for (std::int64_t chunk = first; chunk < last; chunk += rows_per_load) {
    const std::int64_t chunk_end = min(chunk + rows_per_load, last);
    __syncthreads();
    for (std::int64_t i = threadIdx.x; i < (chunk_end - chunk) * heads * dim; i += blockDim.x) {
      queries[i] = q[chunk * heads * dim + i];
    }
    __syncthreads();
    for (std::int64_t t = chunk; t < chunk_end; ++t) {
      const std::int32_t slot = slots[t];
      const std::int32_t pos = positions[t];
      if (!valid_row(slot, pos, slot_count, capacity)) {
        continue;
      }
      const int blocks = (pos + 1) / ratio;
      if (blocks <= budget || b >= blocks) {
        continue;
      }
      if (slot != key_slot) {
        key.load(cache, static_cast<std::int64_t>(slot) * capacity +
                            static_cast<std::int64_t>(b) * ratio + ratio - 1);
        key_slot = slot;
      }
      const float* qt = queries + (t - chunk) * heads * dim;
      float score = 0.0f;
      for (int h = 0; h < heads; ++h) {
        const float* qh = qt + h * dim;
        float part[kLanes];
#pragma unroll
        for (int l = 0; l < kLanes; ++l) {
          const float4 qv = *reinterpret_cast<const float4*>(qh + 4 * l);
          float acc = 0.0f;
          acc = __fmaf_rn(qv.x, key.at(4 * l), acc);
          acc = __fmaf_rn(qv.y, key.at(4 * l + 1), acc);
          acc = __fmaf_rn(qv.z, key.at(4 * l + 2), acc);
          acc = __fmaf_rn(qv.w, key.at(4 * l + 3), acc);
          part[l] = acc;
        }
        butterfly_level<16>(part);
        butterfly_level<8>(part);
        butterfly_level<4>(part);
        butterfly_level<2>(part);
        butterfly_level<1>(part);
        const float sum = part[0] > 0.0f ? part[0] : 0.0f;
        score = __fmaf_rn(sum, weight, score);
      }
      workspace[t * (capacity / ratio) + b] = score;
    }
  }
}

// The scores of the complete blocks of each row that has more than `budget` of them, one warp per
// block, into the row's part of the workspace. The grid's y is the token; its x strides over the
// blocks, so a decode step's one token still spreads over the whole device.
template <typename Keys>
__global__ void qsa_score_kernel(const float* q, Keys cache, const std::int32_t* slots,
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
  for (int b = blockIdx.x * warps + threadIdx.x / kLanes; b < blocks; b += gridDim.x * warps) {
    const float score = block_score(qt, heads, cache,
                                    static_cast<std::int64_t>(slot) * capacity +
                                        static_cast<std::int64_t>(b) * ratio + ratio - 1,
                                    weight, lane);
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
  const float theta_scale = powf(base, -2.0f / static_cast<float>(rotary_dim));
  if (cache.dtype() == DType::kU8) {
    auto* bytes = static_cast<std::uint8_t*>(cache.data());
    const auto* slot_ids = static_cast<const std::int32_t*>(slots.data());
    const auto* pos = static_cast<const std::int32_t*>(positions.data());
    qsa_write_raw_q4_kernel<<<static_cast<unsigned>(n), static_cast<unsigned>(dim), 0,
                              backend.stream()>>>(bytes, static_cast<const float*>(keys.data()),
                                                  keys.strides()[0], slot_ids, pos,
                                                  cache.shape()[0], cache.shape()[1], dim);
    COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    qsa_pool_q4_kernel<<<static_cast<unsigned>(n), static_cast<unsigned>(dim),
                         static_cast<std::size_t>(dim) * sizeof(float), backend.stream()>>>(
        bytes, slot_ids, pos, cache.shape()[0], cache.shape()[1], dim,
        static_cast<const float*>(norm.data()), eps, ratio, static_cast<int>(rotary_dim / 2),
        theta_scale);
    COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::ok();
  }
  qsa_write_keys_kernel<<<static_cast<unsigned>(n), rms_norm_threads(dim),
                          static_cast<std::size_t>(dim) * sizeof(float), backend.stream()>>>(
      static_cast<__half*>(cache.data()), static_cast<const float*>(keys.data()), keys.strides()[0],
      static_cast<const std::int32_t*>(slots.data()),
      static_cast<const std::int32_t*>(positions.data()), cache.shape()[0], cache.shape()[1], dim,
      static_cast<const float*>(norm.data()), eps, ratio, static_cast<int>(rotary_dim / 2),
      theta_scale);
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
  const int heads = static_cast<int>(q.shape()[1]);
  const bool by_groups =
      n >= kRunMinRows && heads > 0 && kRunQueryFloats % (heads * kLanes * 4) == 0;
  const auto score = [&](auto keys) -> Status {
    if (capacity / ratio > budget && by_groups) {
      const dim3 grid(static_cast<unsigned>((capacity / ratio + kRunKeys - 1) / kRunKeys),
                      static_cast<unsigned>((n + kRunRows - 1) / kRunRows));
      qsa_score_rows_kernel<<<grid, kRunKeys, 0, backend.stream()>>>(
          static_cast<const float*>(q.data()), keys, static_cast<const std::int32_t*>(slots.data()),
          static_cast<const std::int32_t*>(positions.data()), n, cache.shape()[0], capacity, heads,
          ratio, budget, weight, static_cast<float*>(workspace.data()));
      COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    } else if (capacity / ratio > budget && score_blocks > 0) {
      const dim3 grid(static_cast<unsigned>(score_blocks), static_cast<unsigned>(n));
      qsa_score_kernel<<<grid, kScoreWarps * kLanes, 0, backend.stream()>>>(
          static_cast<const float*>(q.data()), keys, static_cast<const std::int32_t*>(slots.data()),
          static_cast<const std::int32_t*>(positions.data()), cache.shape()[0], capacity, heads,
          ratio, budget, weight, static_cast<float*>(workspace.data()));
      COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    return Status::ok();
  };
  COOKILLM_RETURN_IF_ERROR(cache.dtype() == DType::kU8
                               ? score(Q4Keys{static_cast<const std::uint8_t*>(cache.data())})
                               : score(F16Keys{static_cast<const __half*>(cache.data())}));
  qsa_select_kernel<<<static_cast<unsigned>(n), kSelectThreads, 0, backend.stream()>>>(
      static_cast<std::int32_t*>(selected.data()), static_cast<std::int32_t*>(counts.data()),
      static_cast<const std::int32_t*>(slots.data()),
      static_cast<const std::int32_t*>(positions.data()), cache.shape()[0], capacity, ratio, budget,
      static_cast<int>(selected.shape()[1]), static_cast<const float*>(workspace.data()));
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
