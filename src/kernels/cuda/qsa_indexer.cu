#include "core/cuda_check.hpp"
#include "kernels/cuda/launch.hpp"
#include "kernels/cuda/q4_0_block.cuh"
#include "kernels/cuda/qsa_indexer.hpp"
#include "kernels/cuda/rms_norm_row.cuh"
#include "kernels/cuda/rope_neox.cuh"
#include "kernels/q4_0.hpp"
#include "kernels/qsa_indexer.hpp"

#include <algorithm>
#include <cstdint>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <string>

#include <cuda_fp16.h>

namespace cookillm::cuda {
namespace {

constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kLanes = 32;

__device__ inline bool valid_row(std::int32_t slot, std::int32_t position,
                                 std::int64_t slot_count,
                                 std::int64_t capacity) {
  return slot >= 0 && slot < slot_count && position >= 0 && position < capacity;
}

// Part 0 (raw key) or 1 (pooled key) of a cache row.
__device__ inline __half *cache_row(__half *cache, std::int64_t slot,
                                    std::int64_t position, int part,
                                    std::int64_t capacity, int dim) {
  return cache + ((slot * capacity + position) * 2 + part) * dim;
}

// One block per token, thread i on values i, i + blockDim.x, ... Writes the raw
// key and, when the token completes a block, pools the block into shared
// memory, norms and rotates it there and stores it in the token's row.
__global__ void
qsa_write_keys_kernel(__half *cache, const float *keys, std::int64_t key_stride,
                      const std::int32_t *slots, const std::int32_t *positions,
                      std::int64_t slot_count, std::int64_t capacity, int dim,
                      const float *norm, float eps, int ratio, int half_rotary,
                      float theta_scale) {
  extern __shared__ float pooled[];
  const std::int64_t t = blockIdx.x;
  const std::int32_t slot = slots[t];
  const std::int32_t pos = positions[t];
  if (!valid_row(slot, pos, slot_count, capacity)) {
    return;
  }
  __half *raw = cache_row(cache, slot, pos, 0, capacity, dim);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    raw[i] = __float2half_rn(keys[t * key_stride + i]);
  }
  if ((pos + 1) % ratio != 0) {
    return;
  }
  // A member written by an earlier step is read from the cache. One this launch
  // writes (this token, or an earlier row of the same run) is read from `keys`,
  // rounded as the cache holds it: its block may not have stored it yet.
  const std::int32_t first = pos - ratio + 1;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    float sum = 0.0f;
    for (int m = 0; m < ratio; ++m) {
      const std::int32_t p = first + m;
      const std::int64_t r = t - (pos - p);
      const bool in_launch = r >= 0 && slots[r] == slot && positions[r] == p;
      const float value =
          in_launch
              ? __half2float(__float2half_rn(keys[r * key_stride + i]))
              : __half2float(cache_row(cache, slot, p, 0, capacity, dim)[i]);
      sum = m == 0 ? value : sum + value;
    }
    pooled[i] = sum * (1.0f / static_cast<float>(ratio));
  }
  rms_norm_row(pooled, nullptr, 0, pooled, norm, dim, eps);
  __syncthreads();
  __half *out = cache_row(cache, slot, pos, 1, capacity, dim);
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

// The q4_0 cache (kernels/q4_0.hpp): a key of `dim` values is dim / 32 blocks,
// part 0 of a row the raw key and part 1 the pooled key. As llama.cpp does, the
// raw keys are all stored first and a block is pooled from its members as the
// cache holds them, so pooling is a second launch.
__device__ inline std::uint8_t *q4_key(std::uint8_t *cache, std::int64_t slot,
                                       std::int64_t position, int part,
                                       std::int64_t capacity, int dim) {
  return cache + ((slot * capacity + position) * 2 + part) * q4_0_bytes(dim);
}

// One block of `dim` threads per token; warp w rounds values 32 w to 32 w + 31
// of the raw key.
__global__ void qsa_write_raw_q4_kernel(std::uint8_t *cache, const float *keys,
                                        std::int64_t key_stride,
                                        const std::int32_t *slots,
                                        const std::int32_t *positions,
                                        std::int64_t slot_count,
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

// One block of `dim` threads per token that completes a block of positions:
// pools the block's stored raw keys into shared memory, norms and rotates them
// there, and rounds the result into the token's pooled key.
__global__ void
qsa_pool_q4_kernel(std::uint8_t *cache, const std::int32_t *slots,
                   const std::int32_t *positions, std::int64_t slot_count,
                   std::int64_t capacity, int dim, const float *norm, float eps,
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
        q4_0_value(q4_key(cache, slot, first + m, 0, capacity, dim) +
                       block * kQ4_0BlockBytes,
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
  quantize_q4_0_warp(pooled[i], q4_key(cache, slot, pos, 1, capacity, dim) +
                                    block * kQ4_0BlockBytes);
}

// The pooled keys the scoring reads, of kLanes * 4 values, by format.
// value(row, i) is value i of the pooled key at row slot * capacity + position.
struct F16Keys {
  const __half *data;
  __device__ float value(std::int64_t row, int i) const {
    return __half2float(data[(row * 2 + 1) * (kLanes * 4) + i]);
  }
  // Values first to first + 15 (first a multiple of 16), each as value()
  // gives it.
  __device__ void values16(std::int64_t row, int first,
                           float (&out)[16]) const {
    const auto *src = reinterpret_cast<const uint4 *>(
        data + (row * 2 + 1) * (kLanes * 4) + first);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 v = src[i];
      const auto *h = reinterpret_cast<const __half2 *>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        out[8 * i + 2 * j] = __low2float(h[j]);
        out[8 * i + 2 * j + 1] = __high2float(h[j]);
      }
    }
  }
};

struct Q4Keys {
  const std::uint8_t *data;
  static constexpr std::int64_t kKeyBytes = q4_0_bytes(kLanes * 4);
  __device__ float value(std::int64_t row, int i) const {
    return q4_0_value(
        data + (row * 2 + 1) * kKeyBytes + i / 32 * kQ4_0BlockBytes, i % 32);
  }
  // Values first to first + 15 (first a multiple of 16), each as value()
  // gives it: one q4_0 block's scale and the 16 bytes holding their nibbles,
  // read 2 bytes at a time (a block is 2-byte aligned).
  __device__ void values16(std::int64_t row, int first,
                           float (&out)[16]) const {
    const auto *block = reinterpret_cast<const std::uint16_t *>(
        data + (row * 2 + 1) * kKeyBytes + first / 32 * kQ4_0BlockBytes);
    const float d = __half2float(__ushort_as_half(block[0]));
    const int shift = 4 * ((first % 32) / 16);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const std::uint16_t pair = block[1 + j];
      out[2 * j] =
          __fmul_rn(static_cast<float>(((pair >> shift) & 0xF) - 8), d);
      out[2 * j + 1] =
          __fmul_rn(static_cast<float>(((pair >> (8 + shift)) & 0xF) - 8), d);
    }
  }
};

constexpr int kSelectThreads = 256;
// Score warps per CUDA block, and the most CUDA blocks per token: about three
// per SM of an RTX 3090.
constexpr int kScoreWarps = 8;
constexpr std::int64_t kScoreGrid = 256;
using BlockScan = cub::BlockScan<int, kSelectThreads>;

// The score of block b of the row, by warp: as lightning_indexer_kernel_vec
// computes it, lane l multiplies and adds values 4l to 4l + 3 of each head in
// order, the lanes' sums meet in an xor butterfly, and each head's rectified
// sum is added times the weight, head by head.
template <typename Keys>
__device__ inline float block_score(const float *q, int heads, Keys keys,
                                    std::int64_t row, float weight, int lane) {
  const float k0 = keys.value(row, 4 * lane);
  const float k1 = keys.value(row, 4 * lane + 1);
  const float k2 = keys.value(row, 4 * lane + 2);
  const float k3 = keys.value(row, 4 * lane + 3);
  float score = 0.0f;
  for (int h = 0; h < heads; ++h) {
    const float *qh = q + h * kLanes * 4 + 4 * lane;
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

// The scores qsa_score_kernel computes, for many rows at once. Each CUDA block
// takes kRunKeys pooled keys, one per thread, and a group of kRunRows rows. A
// thread loads its key into registers once for each slot among the group's rows
// (a run's rows share one), and lane l of a warp scores key k0 + l, so a warp's
// stores are coalesced. A thread computes a key's score alone, with the same
// operations in the same order as block_score: the 32 partial sums lane l of
// block_score forms (four multiply-adds from zero over values 4l to 4l + 3),
// then the sums of the xor butterfly, which pairs l with l ^ 16, then l ^ 8 and
// so on (a sum of two floats does not depend on their order), so each score is
// bit for bit the one block_score gives.
constexpr int kRunKeys = 256; // pooled keys per CUDA block, one per thread
constexpr int kRunRows = 64;  // rows per CUDA block
constexpr int kRunQueryFloats =
    4096; // the queries of the rows in shared memory at once
constexpr int kKeyPairs = 128 / 2;       // half2 pairs of a pooled key
constexpr std::int64_t kRunMinRows = 16; // fewer rows take qsa_score_kernel

// One level of the xor butterfly over the partial sums of 32 lanes, as lane l
// sees it: l and l + offset (l < offset) add their sums.
template <int Offset>
__device__ inline void butterfly_level(float (&part)[kLanes]) {
#pragma unroll
  for (int l = 0; l < Offset; ++l) {
    part[l] = part[l] + part[l + Offset];
  }
}

// A pooled key in a thread's registers, as the format holds it: load(keys, row)
// reads it and at(i) gives value i.
struct F16Key {
  __half2 pairs[kKeyPairs];
  __device__ void load(F16Keys keys, std::int64_t row) {
    const auto *src = reinterpret_cast<const uint4 *>(
        keys.data + (row * 2 + 1) * (kKeyPairs * 2));
#pragma unroll
    for (int i = 0; i < kKeyPairs / 4; ++i) {
      const uint4 v = src[i];
      pairs[4 * i] = *reinterpret_cast<const __half2 *>(&v.x);
      pairs[4 * i + 1] = *reinterpret_cast<const __half2 *>(&v.y);
      pairs[4 * i + 2] = *reinterpret_cast<const __half2 *>(&v.z);
      pairs[4 * i + 3] = *reinterpret_cast<const __half2 *>(&v.w);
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
    qsa_score_rows_kernel(const float *q, Keys cache, const std::int32_t *slots,
                          const std::int32_t *positions, std::int64_t n,
                          std::int64_t slot_count, std::int64_t capacity,
                          int heads, int ratio, int budget, float weight,
                          float *workspace) {
  __shared__ __align__(16) float queries[kRunQueryFloats];
  const std::int64_t first = static_cast<std::int64_t>(blockIdx.y) * kRunRows;
  const std::int64_t last = min(first + kRunRows, n);
  const int b = blockIdx.x * kRunKeys + threadIdx.x;
  const int dim = kLanes * 4;

  // This thread's key, of slot key_slot; a row of another slot loads its own in
  // its place.
  typename KeyOf<Keys>::type key;
  std::int32_t key_slot = -1;
  const int rows_per_load = kRunQueryFloats / (heads * dim);
  for (std::int64_t chunk = first; chunk < last; chunk += rows_per_load) {
    const std::int64_t chunk_end = min(chunk + rows_per_load, last);
    __syncthreads();
    for (std::int64_t i = threadIdx.x; i < (chunk_end - chunk) * heads * dim;
         i += blockDim.x) {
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
      const float *qt = queries + (t - chunk) * heads * dim;
      float score = 0.0f;
      for (int h = 0; h < heads; ++h) {
        const float *qh = qt + h * dim;
        float part[kLanes];
#pragma unroll
        for (int l = 0; l < kLanes; ++l) {
          const float4 qv = *reinterpret_cast<const float4 *>(qh + 4 * l);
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

// The scores of prompt runs with four heads, tiled as a matrix product on CUDA
// cores: a CUDA block takes kTileKeys pooled keys and kTileRows rows, and each
// thread kTileKeysPerThread keys (kTileKeyLanes apart) of kTileRowsPerThread
// rows, every head at once. The 128 values go through in chunks of kTileChunk,
// staged in shared memory as float: a q4_0 chunk is one block, formed as
// q4_0_value forms it. Per head each score is a chain of multiply-adds over the
// values in order, as llama.cpp's lightning_indexer_kernel_tile sums it, then
// each head's rectified sum times the weight, added head by head. Unlike
// qsa_score_rows_kernel this does not reproduce the one-row kernel's order, so
// the scores can differ from it in the last bits.
//
// Rows of more than one slot in a tile are taken slot by slot, the keys staged
// again for each.
constexpr int kTileHeads = 4; // the heads this kernel takes
constexpr int kTileThreads = 256;
constexpr int kTileKeyLanes = 32; // a warp across keys
constexpr int kTileKeysPerThread = 4;
constexpr int kTileRowsPerThread = 4;
constexpr int kTileKeys = kTileKeyLanes * kTileKeysPerThread; // 128
constexpr int kTileRows =
    kTileThreads / kTileKeyLanes * kTileRowsPerThread;       // 32
constexpr int kTileChunk = 32;                               // values per stage
constexpr int kTileKeyStride = kTileKeys + 1;                // floats per value
constexpr int kTileQueryStride = kTileHeads * kTileRows + 4; // floats per value
static_assert(kTileChunk == kQ4_0BlockValues && kLanes * 4 % kTileChunk == 0);

// A thread's share of one stage of the tile, read from global memory into
// registers so that the next stage's reads are in flight while this one is
// multiplied: 16 values of one key (thread t takes key t / 2, values from
// 16 * (t % 2) of the stage) and 16 query values.
struct TileStage {
  float key[16];
  float query[16];
};
static_assert(kTileKeys * kTileChunk / 16 == kTileThreads &&
              kTileRows * kTileHeads * kTileChunk / 16 == kTileThreads);

template <typename Keys>
__device__ inline void
load_tile_stage(TileStage &stage, const Keys &cache, const float *q,
                std::int32_t slot, std::int64_t capacity, int ratio,
                std::int64_t key_count, int first_key, std::int64_t first_row,
                const std::int32_t *row_slot, const int *row_blocks, int first,
                int tid) {
  const int b = first_key + tid / 2;
  if (b < key_count) {
    cache.values16(static_cast<std::int64_t>(slot) * capacity +
                       static_cast<std::int64_t>(b) * ratio + ratio - 1,
                   first + 16 * (tid % 2), stage.key);
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      stage.key[i] = 0.0f;
    }
  }
  // Value j is row r0 + kRowStep * j of head h, value v of the stage.
  constexpr int kRowStep = kTileThreads / (kTileHeads * kTileChunk);
  const int r0 = tid / (kTileHeads * kTileChunk);
  const float *src = q +
                     ((first_row + r0) * kTileHeads + tid / kTileChunk % kTileHeads) *
                         (kLanes * 4) +
                     first + tid % kTileChunk;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int r = r0 + kRowStep * j;
    stage.query[j] = row_slot[r] == slot && row_blocks[r] > 0
                         ? src[j * kRowStep * kTileHeads * (kLanes * 4)]
                         : 0.0f;
  }
}

// Writes a stage into shared memory: the keys as columns of `keys`
// ([kTileChunk][kTileKeyStride]), the queries into `queries`
// ([kTileChunk][kTileQueryStride], heads then rows).
__device__ inline void store_tile_stage(const TileStage &stage, float *keys,
                                        float *queries, int tid) {
  const int k = tid / 2;
  const int v0 = 16 * (tid % 2);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    keys[(v0 + i) * kTileKeyStride + k] = stage.key[i];
  }
  constexpr int kRowStep = kTileThreads / (kTileHeads * kTileChunk);
  float *dst = queries + tid % kTileChunk * kTileQueryStride +
               tid / kTileChunk % kTileHeads * kTileRows +
               tid / (kTileHeads * kTileChunk);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    dst[kRowStep * j] = stage.query[j];
  }
}

template <typename Keys>
__global__ void __launch_bounds__(kTileThreads)
    qsa_score_tile_kernel(const float *q, Keys cache, const std::int32_t *slots,
                          const std::int32_t *positions, std::int64_t n,
                          std::int64_t slot_count, std::int64_t capacity,
                          int ratio, int budget, float weight,
                          float *workspace) {
  __shared__ float keys[kTileChunk * kTileKeyStride];
  __shared__ __align__(16) float queries[kTileChunk * kTileQueryStride];
  __shared__ std::int32_t row_slot[kTileRows];
  __shared__ int row_blocks[kTileRows]; // complete blocks to score, 0 for none
  const int tid = static_cast<int>(threadIdx.x);
  const int first_key = static_cast<int>(blockIdx.x) * kTileKeys;
  const std::int64_t first_row =
      static_cast<std::int64_t>(blockIdx.y) * kTileRows;

  if (tid < kTileRows) {
    const std::int64_t t = first_row + tid;
    std::int32_t slot = -1;
    int blocks = 0;
    if (t < n && valid_row(slots[t], positions[t], slot_count, capacity)) {
      slot = slots[t];
      blocks = (positions[t] + 1) / ratio;
      blocks = blocks > budget ? blocks : 0;
    }
    row_slot[tid] = slot;
    row_blocks[tid] = blocks;
  }
  __syncthreads();
  int most = 0;
  for (int r = 0; r < kTileRows; ++r) {
    most = max(most, row_blocks[r]);
  }
  if (first_key >= most) {
    return;
  }

  const int lane = tid % kTileKeyLanes;
  const int first_own_row = tid / kTileKeyLanes * kTileRowsPerThread;
  const std::int64_t key_count = capacity / ratio;
  // Each distinct slot of the tile's rows, in row order.
  for (int s = 0; s < kTileRows; ++s) {
    const std::int32_t slot = row_slot[s];
    bool first_of_slot = slot >= 0 && row_blocks[s] > 0;
    for (int e = 0; e < s && first_of_slot; ++e) {
      first_of_slot = row_slot[e] != slot || row_blocks[e] == 0;
    }
    if (!first_of_slot) {
      continue;
    }
    float qk[kTileRowsPerThread][kTileHeads][kTileKeysPerThread] = {};
    TileStage stage;
    load_tile_stage(stage, cache, q, slot, capacity, ratio, key_count,
                    first_key, first_row, row_slot, row_blocks, 0, tid);
    for (int first = 0; first < kLanes * 4; first += kTileChunk) {
      __syncthreads(); // the chunk before is consumed
      store_tile_stage(stage, keys, queries, tid);
      __syncthreads();
      if (first + kTileChunk < kLanes * 4) {
        load_tile_stage(stage, cache, q, slot, capacity, ratio, key_count,
                        first_key, first_row, row_slot, row_blocks,
                        first + kTileChunk, tid);
      }
#pragma unroll 4
      for (int v = 0; v < kTileChunk; ++v) {
        float k[kTileKeysPerThread];
#pragma unroll
        for (int j = 0; j < kTileKeysPerThread; ++j) {
          k[j] = keys[v * kTileKeyStride + lane + j * kTileKeyLanes];
        }
#pragma unroll
        for (int h = 0; h < kTileHeads; ++h) {
          const float4 qv = *reinterpret_cast<const float4 *>(
              &queries[v * kTileQueryStride + h * kTileRows + first_own_row]);
          const float qr[kTileRowsPerThread] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
          for (int r = 0; r < kTileRowsPerThread; ++r) {
#pragma unroll
            for (int j = 0; j < kTileKeysPerThread; ++j) {
              qk[r][h][j] = __fmaf_rn(k[j], qr[r], qk[r][h][j]);
            }
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < kTileRowsPerThread; ++r) {
      const int row = first_own_row + r;
      if (row_slot[row] != slot || row_blocks[row] == 0) {
        continue;
      }
      float *row_scores = workspace + (first_row + row) * key_count;
#pragma unroll
      for (int j = 0; j < kTileKeysPerThread; ++j) {
        const int b = first_key + lane + j * kTileKeyLanes;
        if (b >= row_blocks[row]) {
          continue;
        }
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < kTileHeads; ++h) {
          score = __fmaf_rn(fmaxf(qk[r][h][j], 0.0f), weight, score);
        }
        row_scores[b] = score;
      }
    }
  }
}

// The scores of the complete blocks of each row that has more than `budget` of
// them, one warp per block, into the row's part of the workspace. The grid's y
// is the token; its x strides over the blocks, so a decode step's one token
// still spreads over the whole device.
template <typename Keys>
__global__ void
qsa_score_kernel(const float *q, Keys cache, const std::int32_t *slots,
                 const std::int32_t *positions, std::int64_t slot_count,
                 std::int64_t capacity, int heads, int ratio, int budget,
                 float weight, float *workspace) {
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
  float *scores = workspace + t * (capacity / ratio);
  const int lane = threadIdx.x % kLanes;
  const int warps = blockDim.x / kLanes;
  const float *qt = q + t * heads * kLanes * 4;
  for (int b = blockIdx.x * warps + threadIdx.x / kLanes; b < blocks;
       b += gridDim.x * warps) {
    const float score =
        block_score(qt, heads, cache,
                    static_cast<std::int64_t>(slot) * capacity +
                        static_cast<std::int64_t>(b) * ratio + ratio - 1,
                    weight, lane);
    if (lane == 0) {
      scores[b] = score;
    }
  }
}

// The pick of a row's budget blocks from the scores qsa_score_kernel left,
// split across the row's chunks of kQsaSelectChunk scores so many CUDA blocks
// share a row: grid (chunks / span, n), each CUDA block taking `span`
// consecutive chunks.
//
// A radix select, eight bits at a time from the top (non-negative floats order
// as their bits do), finds the budget-th largest score, the cut. Each of four
// passes adds every chunk's histogram of the scores that match the prefix found
// so far into the row's histogram for that pass; the next pass, and the
// counting and writing launches, rebuild the prefix from those histograms. Then
// each chunk counts its scores above the cut and at it, and each chunk writes
// its blocks above the cut and its share of the lowest-numbered blocks at it,
// in block order, after those of the chunks before it. The tail of the row
// follows the budget's blocks.
//
// A row with at most `budget` complete blocks reads every position, and a row
// outside the cache reads none; the writing launch's block holding chunk 0
// writes both.

// The rows the pick splits: those with more complete blocks than the budget.
__device__ inline int picked_blocks(const std::int32_t *slots,
                                    const std::int32_t *positions,
                                    std::int64_t t, std::int64_t slot_count,
                                    std::int64_t capacity, int ratio,
                                    int budget) {
  const std::int32_t pos = positions[t];
  if (!valid_row(slots[t], pos, slot_count, capacity)) {
    return 0;
  }
  const int blocks = (pos + 1) / ratio;
  return blocks > budget ? blocks : 0;
}

struct Cut {
  unsigned prefix; // the bits found so far
  unsigned mask;   // which bits those are
  int needed; // how many blocks at or below the prefix are still to be taken
};

// The cut after `passes` passes of the row's histograms, rebuilt by the whole
// block: in each pass thread i holds bin 255 - i, a scan counts the blocks in
// the bins above it, and the thread whose bin holds the needed-th block extends
// the prefix. As a walk down the bins from the top, without its serial chain of
// global reads.
__device__ inline Cut shared_cut(const unsigned *histograms, int passes,
                                 int budget) {
  __shared__ Cut cut;
  __shared__ typename BlockScan::TempStorage scan;
  if (threadIdx.x == 0) {
    cut = Cut{0u, 0u, budget};
  }
  __syncthreads();
  const int bin = 255 - static_cast<int>(threadIdx.x);
  for (int p = 0; p < passes; ++p) {
    const int count = static_cast<int>(histograms[p * 256 + bin]);
    int above = 0;
    BlockScan(scan).ExclusiveSum(count, above);
    const int needed = cut.needed;
    __syncthreads();
    if (above < needed && above + count >= needed) {
      const int shift = 24 - 8 * p;
      cut.prefix |= static_cast<unsigned>(bin) << shift;
      cut.mask |= 255u << shift;
      cut.needed = needed - above;
    }
    __syncthreads();
  }
  return cut;
}

static_assert(kSelectThreads == 256,
              "shared_cut gives each thread one radix bin");
// The pick's CUDA blocks to aim for, about twelve per SM of an RTX 3090, and
// the most chunks one block takes.
constexpr std::int64_t kPickBlocks = 1024;
constexpr std::int64_t kMaxSpan = 16;
constexpr int kPerThread = static_cast<int>(kQsaSelectChunk) / kSelectThreads;
static_assert(kPerThread * kSelectThreads == kQsaSelectChunk);

// Pass `pass` of the radix select over the block's chunks: their histogram of
// the matching scores' next 8 bits, added into the row's. Lanes with the same
// bin add once, by their lowest lane.
__global__ void qsa_pick_histogram_kernel(
    const float *scores, unsigned *histograms, const std::int32_t *slots,
    const std::int32_t *positions, std::int64_t slot_count,
    std::int64_t capacity, int ratio, int budget, int span, int pass) {
  __shared__ unsigned histogram[256];
  const std::int64_t t = blockIdx.y;
  const int blocks =
      picked_blocks(slots, positions, t, slot_count, capacity, ratio, budget);
  const int begin =
      static_cast<int>(blockIdx.x) * span * static_cast<int>(kQsaSelectChunk);
  if (begin >= blocks) {
    return;
  }
  const int end = min(blocks, begin + span * static_cast<int>(kQsaSelectChunk));
  const float *row_scores = scores + t * (capacity / ratio);
  unsigned *row_histograms = histograms + t * kQsaSelectHistogramWords;
  const Cut cut = shared_cut(row_histograms, pass, budget);
  histogram[threadIdx.x] = 0;
  __syncthreads();
  const int shift = 24 - 8 * pass;
  const int lane = threadIdx.x % kLanes;
  for (int base = begin; base < end; base += kSelectThreads) {
    const int b = base + static_cast<int>(threadIdx.x);
    unsigned bin = 256; // none
    if (b < end) {
      const unsigned bits = __float_as_uint(row_scores[b]);
      if ((bits & cut.mask) == cut.prefix) {
        bin = (bits >> shift) & 255u;
      }
    }
    const unsigned peers = __match_any_sync(kFullMask, bin);
    if (bin < 256 && lane == __ffs(peers) - 1) {
      atomicAdd(&histogram[bin], static_cast<unsigned>(__popc(peers)));
    }
  }
  __syncthreads();
  if (histogram[threadIdx.x] != 0) {
    atomicAdd(&row_histograms[pass * 256 + threadIdx.x],
              histogram[threadIdx.x]);
  }
}

// Thread i's scores in a chunk are those at chunk positions kPerThread * i to
// kPerThread * i + kPerThread - 1, so the threads' runs are in block order.
__device__ inline void chunk_run(const float *row_scores, int begin, int blocks,
                                 unsigned *bits, bool *in) {
  for (int k = 0; k < kPerThread; ++k) {
    const int b = begin + static_cast<int>(threadIdx.x) * kPerThread + k;
    in[k] = b < blocks;
    bits[k] = in[k] ? __float_as_uint(row_scores[b]) : 0u;
  }
}

// For each of the block's chunks, how many of its scores are above the cut and
// how many at it.
__global__ void
qsa_pick_count_kernel(const float *scores, const unsigned *histograms,
                      unsigned *chunk_counts, const std::int32_t *slots,
                      const std::int32_t *positions, std::int64_t slot_count,
                      std::int64_t capacity, int ratio, int budget, int span) {
  using BlockReduce = cub::BlockReduce<int, kSelectThreads>;
  __shared__ typename BlockReduce::TempStorage reduce;
  const std::int64_t t = blockIdx.y;
  const int blocks =
      picked_blocks(slots, positions, t, slot_count, capacity, ratio, budget);
  const int first = static_cast<int>(blockIdx.x) * span;
  if (first * static_cast<int>(kQsaSelectChunk) >= blocks) {
    return;
  }
  const Cut cut =
      shared_cut(histograms + t * kQsaSelectHistogramWords, 4, budget);
  const float *row_scores = scores + t * (capacity / ratio);
  unsigned *row_counts =
      chunk_counts + t * qsa_select_chunks(capacity, ratio) * 2;
  for (int c = first;
       c < first + span && c * static_cast<int>(kQsaSelectChunk) < blocks;
       ++c) {
    unsigned bits[kPerThread];
    bool in[kPerThread];
    chunk_run(row_scores, c * static_cast<int>(kQsaSelectChunk), blocks, bits,
              in);
    int above = 0;
    int at = 0;
    for (int k = 0; k < kPerThread; ++k) {
      above += in[k] && bits[k] > cut.prefix ? 1 : 0;
      at += in[k] && bits[k] == cut.prefix ? 1 : 0;
    }
    above = BlockReduce(reduce).Sum(above);
    __syncthreads();
    at = BlockReduce(reduce).Sum(at);
    __syncthreads();
    if (threadIdx.x == 0) {
      row_counts[c * 2] = static_cast<unsigned>(above);
      row_counts[c * 2 + 1] = static_cast<unsigned>(at);
    }
  }
}

// For each of the block's chunks, its taken blocks at the offset the chunks
// before it leave: all of them above the cut, and the ties at it while fewer
// than `needed` have been taken in block order. The block holding chunk 0 also
// writes the row's tail and count, and whole rows that read every position or
// none.
__global__ void
qsa_pick_write_kernel(std::int32_t *selected, std::int32_t *counts,
                      const float *scores, const unsigned *histograms,
                      const unsigned *chunk_counts, const std::int32_t *slots,
                      const std::int32_t *positions, std::int64_t slot_count,
                      std::int64_t capacity, int ratio, int budget, int width,
                      int span) {
  using BlockReduce = cub::BlockReduce<int, kSelectThreads>;
  __shared__ typename BlockReduce::TempStorage reduce;
  __shared__ typename BlockScan::TempStorage scan;
  __shared__ int before[2]; // blocks above the cut and ties in the chunks
                            // before this block's
  const std::int64_t t = blockIdx.y;
  const std::int32_t slot = slots[t];
  const std::int32_t pos = positions[t];
  std::int32_t *row = selected + t * width;
  const int first = static_cast<int>(blockIdx.x) * span;
  if (!valid_row(slot, pos, slot_count, capacity)) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      counts[t] = 0;
    }
    return;
  }
  const int blocks = (pos + 1) / ratio;
  if (blocks <= budget) {
    if (blockIdx.x == 0) {
      for (int p = threadIdx.x; p <= pos; p += blockDim.x) {
        row[p] = p;
      }
      if (threadIdx.x == 0) {
        counts[t] = pos + 1;
      }
    }
    return;
  }
  if (first * static_cast<int>(kQsaSelectChunk) >= blocks) {
    return;
  }
  if (blockIdx.x == 0) {
    const int tail_start = blocks * ratio;
    for (int p = tail_start + threadIdx.x; p <= pos; p += blockDim.x) {
      row[budget * ratio + (p - tail_start)] = p;
    }
    if (threadIdx.x == 0) {
      counts[t] = budget * ratio + (pos + 1 - tail_start);
    }
  }
  const Cut cut =
      shared_cut(histograms + t * kQsaSelectHistogramWords, 4, budget);
  const unsigned *row_counts =
      chunk_counts + t * qsa_select_chunks(capacity, ratio) * 2;
  int above_before = 0;
  int ties_before = 0;
  for (int c = threadIdx.x; c < first; c += blockDim.x) {
    above_before += static_cast<int>(row_counts[c * 2]);
    ties_before += static_cast<int>(row_counts[c * 2 + 1]);
  }
  above_before = BlockReduce(reduce).Sum(above_before);
  __syncthreads();
  ties_before = BlockReduce(reduce).Sum(ties_before);
  if (threadIdx.x == 0) {
    before[0] = above_before;
    before[1] = ties_before;
  }
  __syncthreads();
  above_before = before[0];
  ties_before = before[1];

  const float *row_scores = scores + t * (capacity / ratio);
  for (int c = first;
       c < first + span && c * static_cast<int>(kQsaSelectChunk) < blocks;
       ++c) {
    const int begin = c * static_cast<int>(kQsaSelectChunk);
    unsigned bits[kPerThread];
    bool in[kPerThread];
    chunk_run(row_scores, begin, blocks, bits, in);
    int ties_here = 0;
    for (int k = 0; k < kPerThread; ++k) {
      ties_here += in[k] && bits[k] == cut.prefix ? 1 : 0;
    }
    int tie_rank = 0;
    BlockScan(scan).ExclusiveSum(ties_here, tie_rank);
    __syncthreads();
    bool take[kPerThread];
    int taken = 0;
    for (int k = 0; k < kPerThread; ++k) {
      const bool at = in[k] && bits[k] == cut.prefix;
      take[k] = (in[k] && bits[k] > cut.prefix) ||
                (at && ties_before + tie_rank < cut.needed);
      tie_rank += at ? 1 : 0;
      taken += take[k] ? 1 : 0;
    }
    int out = 0;
    BlockScan(scan).ExclusiveSum(taken, out);
    __syncthreads();
    out += above_before + min(ties_before, cut.needed);
    for (int k = 0; k < kPerThread; ++k) {
      if (take[k]) {
        const int b = begin + static_cast<int>(threadIdx.x) * kPerThread + k;
        for (int m = 0; m < ratio; ++m) {
          row[out * ratio + m] = b * ratio + m;
        }
        ++out;
      }
    }
    above_before += static_cast<int>(row_counts[c * 2]);
    ties_before += static_cast<int>(row_counts[c * 2 + 1]);
  }
}

} // namespace

Status qsa_write_keys(CudaBackend &backend, const TensorView &cache,
                      const TensorView &keys, const TensorView &slots,
                      const TensorView &positions, const TensorView &norm,
                      float eps, int ratio, std::int64_t rotary_dim,
                      float base) {
  const std::int64_t n = keys.shape()[0];
  const auto dim = static_cast<int>(keys.shape()[1]);
  if (n == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(n));
  const float theta_scale = powf(base, -2.0f / static_cast<float>(rotary_dim));
  if (cache.dtype() == DType::kU8) {
    auto *bytes = static_cast<std::uint8_t *>(cache.data());
    const auto *slot_ids = static_cast<const std::int32_t *>(slots.data());
    const auto *pos = static_cast<const std::int32_t *>(positions.data());
    qsa_write_raw_q4_kernel<<<static_cast<unsigned>(n),
                              static_cast<unsigned>(dim), 0,
                              backend.stream()>>>(
        bytes, static_cast<const float *>(keys.data()), keys.strides()[0],
        slot_ids, pos, cache.shape()[0], cache.shape()[1], dim);
    COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    qsa_pool_q4_kernel<<<static_cast<unsigned>(n), static_cast<unsigned>(dim),
                         static_cast<std::size_t>(dim) * sizeof(float),
                         backend.stream()>>>(
        bytes, slot_ids, pos, cache.shape()[0], cache.shape()[1], dim,
        static_cast<const float *>(norm.data()), eps, ratio,
        static_cast<int>(rotary_dim / 2), theta_scale);
    COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::ok();
  }
  qsa_write_keys_kernel<<<static_cast<unsigned>(n), rms_norm_threads(dim),
                          static_cast<std::size_t>(dim) * sizeof(float),
                          backend.stream()>>>(
      static_cast<__half *>(cache.data()),
      static_cast<const float *>(keys.data()), keys.strides()[0],
      static_cast<const std::int32_t *>(slots.data()),
      static_cast<const std::int32_t *>(positions.data()), cache.shape()[0],
      cache.shape()[1], dim, static_cast<const float *>(norm.data()), eps,
      ratio, static_cast<int>(rotary_dim / 2), theta_scale);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status qsa_select(CudaBackend &backend, const TensorView &selected,
                  const TensorView &counts, const TensorView &q,
                  const TensorView &cache, const TensorView &slots,
                  const TensorView &positions, int ratio, std::int64_t top_k,
                  float weight, const TensorView &workspace) {
  const std::int64_t n = q.shape()[0];
  if (n == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(n));
  if (n > 65535) {
    return Status(StatusCode::kInvalidArgument,
                  "qsa_select: " + std::to_string(n) +
                      " rows, more than a grid's 65535");
  }
  const std::int64_t capacity = cache.shape()[1];
  const int budget = static_cast<int>(top_k / ratio);
  // Enough CUDA blocks of score warps to cover the device; each strides over
  // the row's blocks.
  const std::int64_t score_blocks = std::min<std::int64_t>(
      (capacity / ratio + kScoreWarps - 1) / kScoreWarps, kScoreGrid);
  const int heads = static_cast<int>(q.shape()[1]);
  const bool by_groups = n >= kRunMinRows && heads > 0 &&
                         kRunQueryFloats % (heads * kLanes * 4) == 0;
  const auto score = [&](auto keys) -> Status {
    if (capacity / ratio > budget && n >= kRunMinRows && heads == kTileHeads) {
      const dim3 grid(
          static_cast<unsigned>((capacity / ratio + kTileKeys - 1) / kTileKeys),
          static_cast<unsigned>((n + kTileRows - 1) / kTileRows));
      qsa_score_tile_kernel<<<grid, kTileThreads, 0, backend.stream()>>>(
          static_cast<const float *>(q.data()), keys,
          static_cast<const std::int32_t *>(slots.data()),
          static_cast<const std::int32_t *>(positions.data()), n,
          cache.shape()[0], capacity, ratio, budget, weight,
          static_cast<float *>(workspace.data()));
      COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    } else if (capacity / ratio > budget && by_groups) {
      const dim3 grid(
          static_cast<unsigned>((capacity / ratio + kRunKeys - 1) / kRunKeys),
          static_cast<unsigned>((n + kRunRows - 1) / kRunRows));
      qsa_score_rows_kernel<<<grid, kRunKeys, 0, backend.stream()>>>(
          static_cast<const float *>(q.data()), keys,
          static_cast<const std::int32_t *>(slots.data()),
          static_cast<const std::int32_t *>(positions.data()), n,
          cache.shape()[0], capacity, heads, ratio, budget, weight,
          static_cast<float *>(workspace.data()));
      COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    } else if (capacity / ratio > budget && score_blocks > 0) {
      const dim3 grid(static_cast<unsigned>(score_blocks),
                      static_cast<unsigned>(n));
      qsa_score_kernel<<<grid, kScoreWarps * kLanes, 0, backend.stream()>>>(
          static_cast<const float *>(q.data()), keys,
          static_cast<const std::int32_t *>(slots.data()),
          static_cast<const std::int32_t *>(positions.data()), cache.shape()[0],
          capacity, heads, ratio, budget, weight,
          static_cast<float *>(workspace.data()));
      COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    return Status::ok();
  };
  COOKILLM_RETURN_IF_ERROR(
      cache.dtype() == DType::kU8
          ? score(Q4Keys{static_cast<const std::uint8_t *>(cache.data())})
          : score(F16Keys{static_cast<const __half *>(cache.data())}));
  // The pick, over a grid of the row's chunks: four radix passes, then counts,
  // then the writes.
  const std::int64_t row_scores = capacity / ratio;
  const std::int64_t chunks = qsa_select_chunks(capacity, ratio);
  auto *scores = static_cast<float *>(workspace.data());
  auto *histograms = reinterpret_cast<unsigned *>(scores + n * row_scores);
  unsigned *chunk_counts = histograms + n * kQsaSelectHistogramWords;
  const auto *slot_ids = static_cast<const std::int32_t *>(slots.data());
  const auto *pos = static_cast<const std::int32_t *>(positions.data());
  const std::int64_t slot_count = cache.shape()[0];
  // Chunks per CUDA block: one while the rows' chunks fill the device a few
  // times over, then more, so many rows do not pay a block's fixed costs per
  // chunk.
  const std::int64_t span =
      std::clamp<std::int64_t>(n * chunks / kPickBlocks, 1, kMaxSpan);
  const dim3 grid(static_cast<unsigned>(
                      std::max<std::int64_t>((chunks + span - 1) / span, 1)),
                  static_cast<unsigned>(n));
  const int span_arg = static_cast<int>(span);
  if (row_scores > budget) {
    COOKILLM_CUDA_RETURN_IF_ERROR(
        cudaMemsetAsync(histograms, 0,
                        static_cast<std::size_t>(n * kQsaSelectHistogramWords) *
                            sizeof(unsigned),
                        backend.stream()));
    for (int pass = 0; pass < 4; ++pass) {
      qsa_pick_histogram_kernel<<<grid, kSelectThreads, 0, backend.stream()>>>(
          scores, histograms, slot_ids, pos, slot_count, capacity, ratio,
          budget, span_arg, pass);
      COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    qsa_pick_count_kernel<<<grid, kSelectThreads, 0, backend.stream()>>>(
        scores, histograms, chunk_counts, slot_ids, pos, slot_count, capacity,
        ratio, budget, span_arg);
    COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  }
  qsa_pick_write_kernel<<<grid, kSelectThreads, 0, backend.stream()>>>(
      static_cast<std::int32_t *>(selected.data()),
      static_cast<std::int32_t *>(counts.data()), scores, histograms,
      chunk_counts, slot_ids, pos, slot_count, capacity, ratio, budget,
      static_cast<int>(selected.shape()[1]), span_arg);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
