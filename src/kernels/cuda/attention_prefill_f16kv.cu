// Sparse prefill attention on tensor cores: kernels/attention_prefill_f16kv.hpp.
//
// Two kernels. tile_union_kernel merges the selections of a tile's tokens, each an increasing
// list, into one increasing list of cells, each entry packed as (bits << 24) | cell with bit i set
// when token i of the tile chose the cell, and pads it with empty entries to whole chunks.
// attention_kernel then takes one tile and one key/value head per CUDA block. Its 64 rows are the
// tile's 8 tokens times the head's 8 query heads, row = token * 8 + head; warp w holds rows
// 16 w to 16 w + 15, tokens 2 w and 2 w + 1. q is rounded to float16 once and kept in registers
// as the A operand of every product. For each chunk of 32 listed cells the block gathers their
// keys, then their values, into shared memory (the gather, a Cells type, is the only code that
// reads the cache and the one that knows its format), computes the 16 x 32 scores of each warp on
// tensor cores with float32 sums, sets the scores of cells a row's token did not choose to -inf,
// and runs an online softmax in base 2. Each weight is rounded to float16 for the product with the
// values, and the row's sum of weights is taken over the rounded weights, so the result is a
// weighted mean of the values with weights that sum to one up to the float32 sums.

#include "core/cuda_check.hpp"
#include "kernels/attention_prefill_f16kv.hpp"
#include "kernels/cuda/attention_prefill_f16kv.hpp"
#include "kernels/cuda/mma_sm80.cuh"
#include "kernels/q4_0.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cub/block/block_scan.cuh>

#include <cuda_fp16.h>

namespace cookillm::cuda {
namespace {

using namespace sm80;

constexpr int kTile = static_cast<int>(kAttentionPrefillTileTokens);
constexpr int kGroup = static_cast<int>(kAttentionPrefillGroup);
constexpr int kDim = static_cast<int>(kAttentionPrefillDim);
constexpr int kRows = kTile * kGroup;
constexpr int kWarps = kRows / 16;
constexpr int kThreads = kWarps * 32;
constexpr int kChunk = 32;           // cells per chunk
constexpr int kRowChunks = kDim / 8; // 16-byte pieces of a row of float16 values
constexpr int kSliceCount = kDim / 16;
constexpr int kCellBits = 24;
constexpr std::uint32_t kCellMask = (1u << kCellBits) - 1;
// The union: one warp per token of a tile, over windows of kWindowWords * 32 cells.
constexpr int kUnionThreads = 32 * 8;
constexpr int kWindowWords = 1024;
constexpr int kWordsPerThread = kWindowWords / kUnionThreads;
constexpr std::int64_t kAlign = 256;
constexpr double kLog2E = 1.4426950408889634;

static_assert(kTile == 8 && kGroup == 8, "a row's token and head are its index's two octal digits");
static_assert(kTile <= 32 - kCellBits, "a tile's token bits fit above the cell");

std::int64_t aligned(std::int64_t bytes) {
  return (bytes + kAlign - 1) / kAlign * kAlign;
}

std::int64_t list_capacity(std::int64_t width, std::int64_t capacity) {
  const std::int64_t most = std::min(kTile * width, capacity);
  return (most + kChunk - 1) / kChunk * kChunk;
}

// Where 16-byte piece `piece` of row `row` of a [rows][kDim] float16 tile lives: the pieces are
// permuted within each row by the row's index modulo 8, so the 8 rows an ldmatrix reads at one
// piece fall in different banks.
__device__ inline int swizzled(int row, int piece) {
  return row * kDim + ((piece ^ (row & 7)) * 8);
}

// One block per tile, warp i following token i's list. The cells are taken a window of kWindow at
// a time: each warp sets its token's bits in a bitmap of the window, then the block emits every
// cell of the union in order, each thread a run of words placed by a scan of their counts. The
// next window starts at the lowest cell still to come, so a window is spent only where cells are.
__global__ void __launch_bounds__(kUnionThreads)
    tile_union_kernel(std::uint32_t* lists, std::int32_t* list_counts, const std::int32_t* selected,
                      const std::int32_t* counts, std::int64_t width, int n, std::int64_t list_cap,
                      std::int64_t capacity) {
  using Scan = cub::BlockScan<int, kUnionThreads>;
  __shared__ std::uint32_t bitmap[kTile][kWindowWords];
  __shared__ typename Scan::TempStorage scratch;
  __shared__ std::int32_t next_cell[kTile];
  const int tile = blockIdx.x;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int token = tile * kTile + warp;
  const std::int32_t* list = selected + static_cast<std::int64_t>(token) * width;
  const std::int64_t count =
      token < n ? std::min<std::int64_t>(std::max(counts[token], 0), width) : 0;
  std::int64_t at = 0; // this warp's position in its list
  std::uint32_t* out = lists + static_cast<std::int64_t>(tile) * list_cap;
  std::int64_t written = 0;

  // The warp's next cell in the cache, past any outside it; INT_MAX once there is none.
  const auto next = [&]() -> std::int32_t {
    while (at < count) {
      const std::int64_t i = at + lane;
      const std::int32_t cell = i < count ? list[i] : INT_MAX;
      const bool inside = cell >= 0 && cell < capacity;
      const unsigned before = __ballot_sync(0xffffffffu, i < count && cell < 0);
      const unsigned found = __ballot_sync(0xffffffffu, i < count && inside);
      if (found != 0) {
        const int first = __ffs(static_cast<int>(found)) - 1;
        at += first;
        return __shfl_sync(0xffffffffu, cell, first);
      }
      if (before != 0xffffffffu) {
        // A cell past the cache: the rest of the increasing list is too.
        at = count;
        break;
      }
      at += 32;
    }
    return INT_MAX;
  };

  std::int32_t mine = next();
  while (true) {
    if (lane == 0) {
      next_cell[warp] = mine;
    }
    for (int i = threadIdx.x; i < kTile * kWindowWords; i += kUnionThreads) {
      (&bitmap[0][0])[i] = 0;
    }
    __syncthreads();
    std::int32_t lowest = INT_MAX;
    for (int j = 0; j < kTile; ++j) {
      lowest = min(lowest, next_cell[j]);
    }
    if (lowest == INT_MAX) {
      break;
    }
    const std::int64_t window = lowest / 32 * 32;
    const std::int64_t window_end = window + kWindowWords * 32;
    // This warp's cells in the window, 32 at a time from the next one; the list is increasing,
    // so the cells below the window's end are the first lanes.
    while (mine < window_end) {
      const std::int64_t i = at + lane;
      const std::int32_t cell = i < count ? list[i] : INT_MAX;
      const bool below = i < count && cell < window_end && cell < capacity;
      if (below && cell >= 0) {
        atomicOr(&bitmap[warp][(cell - window) / 32], 1u << ((cell - window) % 32));
      }
      at += __popc(__ballot_sync(0xffffffffu, below));
      mine = next();
    }
    __syncthreads();

    // Each thread emits the union cells of kWordsPerThread consecutive words.
    std::uint32_t words[kWordsPerThread];
    int found = 0;
#pragma unroll
    for (int w = 0; w < kWordsPerThread; ++w) {
      std::uint32_t any = 0;
#pragma unroll
      for (int j = 0; j < kTile; ++j) {
        any |= bitmap[j][threadIdx.x * kWordsPerThread + w];
      }
      words[w] = any;
      found += __popc(any);
    }
    int offset = 0;
    int total = 0;
    Scan(scratch).ExclusiveSum(found, offset, total);
#pragma unroll
    for (int w = 0; w < kWordsPerThread; ++w) {
      const int word = threadIdx.x * kWordsPerThread + w;
      for (std::uint32_t rest = words[w]; rest != 0; rest &= rest - 1) {
        const int b = __ffs(static_cast<int>(rest)) - 1;
        std::uint32_t bits = 0;
#pragma unroll
        for (int j = 0; j < kTile; ++j) {
          bits |= ((bitmap[j][word] >> b) & 1u) << j;
        }
        const std::int64_t place = written + offset++;
        if (place < list_cap) {
          out[place] = (bits << kCellBits) | static_cast<std::uint32_t>(
                                                 window + static_cast<std::int64_t>(word) * 32 + b);
        }
      }
    }
    written += total;
    __syncthreads();
  }
  written = std::min(written, list_cap);
  const std::int64_t padded = (written + kChunk - 1) / kChunk * kChunk;
  for (std::int64_t i = written + threadIdx.x; i < padded; i += kUnionThreads) {
    out[i] = 0;
  }
  if (threadIdx.x == 0) {
    list_counts[tile] = static_cast<std::int32_t>(written);
  }
}

// Copies chunk `chunk` of `list` to `entries` in shared memory, if the list has it.
__device__ inline void stage_entries(std::uint32_t* entries, const std::uint32_t* list, int chunk,
                                     int chunks) {
  constexpr int kCopies = kChunk * sizeof(std::uint32_t) / 16;
  if (chunk < chunks && threadIdx.x < kCopies) {
    cp_async_16(entries + threadIdx.x * 4, list + chunk * kChunk + threadIdx.x * 4);
  }
}

// A Cells type reads one key/value head of one slot of the cache in two steps: fetch(raw, tile,
// entries) starts copying a chunk's cells without waiting, and unpack(tile, raw), once those
// copies have landed and the block has synchronised, writes them to `tile` ([kChunk][kDim],
// swizzled float16). Without kStaged the type has no unpack: its fetch copies straight into the
// tile.

// The cells of an f16 cache [slots, capacity, kv_heads, kDim], copied straight into the tile.
struct F16Cells {
  const __half* data;
  int kv_heads;

  static constexpr bool kStaged = false;
  static constexpr int kRawBytes = 16; // unused

  __device__ F16Cells of(std::int64_t slot, std::int64_t capacity, int group) const {
    return {data + (slot * capacity * kv_heads + group) * kDim, kv_heads};
  }

  // Copies the heads of a chunk's cells, `entries` in shared memory, into `tile`: 16 bytes per
  // copy, kChunk * kRowChunks copies over the block.
  __device__ void fetch(std::uint8_t*, __half* tile, const std::uint32_t* entries) const {
    constexpr int kCopies = kChunk * kRowChunks / kThreads;
    const std::int64_t cell_stride = static_cast<std::int64_t>(kv_heads) * kDim;
#pragma unroll
    for (int j = 0; j < kCopies; ++j) {
      const int i = static_cast<int>(threadIdx.x) + j * kThreads;
      const int cell = i / kRowChunks;
      const int piece = i % kRowChunks;
      const __half* src =
          data + static_cast<std::int64_t>(entries[cell] & kCellMask) * cell_stride + piece * 8;
      cp_async_16(tile + swizzled(cell, piece), src);
    }
  }
};

// The cells of a q4_0 cache [slots, capacity, kv_heads, q4_0_bytes(kDim)] (kernels/q4_0.hpp).
// fetch copies a chunk's heads as they are stored, kHeadBytes each, into `raw` in shared memory;
// unpack dequantizes them to float16: a piece of 8 values of block b is the low or high nibbles
// of 8 of its bytes, each (q - 8) * d rounded once to float16, as llama.cpp's conversion of a q4_0
// cache to float16 rounds it.
struct Q4Cells {
  const std::uint8_t* data;
  int kv_heads;

  static constexpr std::int64_t kHeadBytes = q4_0_bytes(kDim);
  static constexpr bool kStaged = true;
  static constexpr int kRawBytes = kChunk * static_cast<int>(kHeadBytes);
  static constexpr int kPieces = static_cast<int>(kHeadBytes) / 8; // 8-byte copies of a head
  static_assert(kHeadBytes % 8 == 0, "a head is whole 8-byte copies, each aligned");

  __device__ Q4Cells of(std::int64_t slot, std::int64_t capacity, int group) const {
    return {data + (slot * capacity * kv_heads + group) * kHeadBytes, kv_heads};
  }

  __device__ void fetch(std::uint8_t* raw, __half*, const std::uint32_t* entries) const {
    const std::int64_t cell_stride = static_cast<std::int64_t>(kv_heads) * kHeadBytes;
    for (int i = static_cast<int>(threadIdx.x); i < kChunk * kPieces; i += kThreads) {
      const int cell = i / kPieces;
      const int piece = i % kPieces;
      cp_async_8(raw + cell * kHeadBytes + piece * 8,
                 data + static_cast<std::int64_t>(entries[cell] & kCellMask) * cell_stride +
                     piece * 8);
    }
  }

  __device__ void unpack(__half* tile, const std::uint8_t* raw) const {
    constexpr int kCopies = kChunk * kRowChunks / kThreads;
#pragma unroll
    for (int j = 0; j < kCopies; ++j) {
      const int i = static_cast<int>(threadIdx.x) + j * kThreads;
      const int cell = i / kRowChunks;
      const int piece = i % kRowChunks;
      const int part = piece % 4;
      const std::uint8_t* block = raw + cell * kHeadBytes + piece / 4 * kQ4_0BlockBytes;
      const float d = __half2float(*reinterpret_cast<const __half*>(block));
      const auto* bytes = reinterpret_cast<const std::uint16_t*>(block + 2 + (part % 2) * 8);
      const int shift = (part / 2) * 4;
      std::uint32_t packed[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const std::uint16_t two = bytes[w];
        const int q0 = ((two & 0xFF) >> shift) & 0xF;
        const int q1 = ((two >> 8) >> shift) & 0xF;
        packed[w] = pack_half2(static_cast<float>(q0 - 8) * d, static_cast<float>(q1 - 8) * d);
      }
      *reinterpret_cast<uint4*>(tile + swizzled(cell, piece)) =
          make_uint4(packed[0], packed[1], packed[2], packed[3]);
    }
  }
};

template <typename Cells>
__global__ void __launch_bounds__(kThreads, 2)
    attention_kernel(float* out, const float* q, Cells k_cache, Cells v_cache,
                     const std::int32_t* slots, const std::uint32_t* lists,
                     const std::int32_t* list_counts, int n, int heads, int kv_heads,
                     std::int64_t slot_count, std::int64_t capacity, std::int64_t list_cap,
                     float scale_log2) {
  __shared__ __align__(128) __half shared[kRows * kDim];
  // The entries of the chunk in use and of the next, staged a chunk ahead.
  __shared__ __align__(16) std::uint32_t staged[2][kChunk];
  // The keys and the values of a chunk as the cache holds them, for a Cells type that unpacks.
  __shared__ __align__(16) std::uint8_t raw[2][Cells::kRawBytes];
  __half* const k_tile = shared;
  __half* const v_tile = shared + kChunk * kDim;

  const int tile = blockIdx.x;
  const int group = blockIdx.y;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int g = lane / 4;
  const int t = lane % 4;
  const int first = tile * kTile;

  // q's rows, rounded to float16, through shared memory into the A fragments of each warp.
  for (int i = threadIdx.x; i < kRows * kRowChunks; i += kThreads) {
    const int row = i / kRowChunks;
    const int piece = i % kRowChunks;
    const int token = first + row / kGroup;
    uint4 packed = make_uint4(0, 0, 0, 0);
    if (token < n) {
      const float4* src = reinterpret_cast<const float4*>(
          q + (static_cast<std::int64_t>(token) * heads + group * kGroup + row % kGroup) * kDim +
          piece * 8);
      const float4 a = src[0];
      const float4 b = src[1];
      packed = make_uint4(pack_half2(a.x, a.y), pack_half2(a.z, a.w), pack_half2(b.x, b.y),
                          pack_half2(b.z, b.w));
    }
    *reinterpret_cast<uint4*>(shared + swizzled(row, piece)) = packed;
  }
  __syncthreads();
  std::uint32_t qa[kSliceCount][4];
#pragma unroll
  for (int s = 0; s < kSliceCount; ++s) {
    const int row = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
    ldmatrix_x4(qa[s], shared + swizzled(row, 2 * s + (lane >> 4)));
  }
  __syncthreads();

  const std::int32_t slot = slots[0];
  const bool slot_ok = slot >= 0 && slot < slot_count;
  const std::uint32_t* list = lists + static_cast<std::int64_t>(tile) * list_cap;
  const int chunks = slot_ok ? (list_counts[tile] + kChunk - 1) / kChunk : 0;
  const Cells k_cells = k_cache.of(slot_ok ? slot : 0, capacity, group);
  const Cells v_cells = v_cache.of(slot_ok ? slot : 0, capacity, group);
  // This thread's rows: token 2 warp (head g) and token 2 warp + 1 (head g).
  const unsigned bit_low = 1u << (kCellBits + 2 * warp);
  const unsigned bit_high = 1u << (kCellBits + 2 * warp + 1);

  float acc[kDim / 8][4];
#pragma unroll
  for (int d = 0; d < kDim / 8; ++d) {
    acc[d][0] = acc[d][1] = acc[d][2] = acc[d][3] = 0.0f;
  }
  float max_low = -INFINITY;
  float max_high = -INFINITY;
  float sum_low = 0.0f;
  float sum_high = 0.0f;

  // The pipeline: the values of a chunk load while its scores are computed, and the keys of the
  // next chunk with the entries of the one after while its values are summed. A Cells type that
  // unpacks does so once its copies have landed, just before the tile is used.
  stage_entries(staged[0], list, 0, chunks);
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  if (chunks > 0) {
    k_cells.fetch(raw[0], k_tile, staged[0]);
  }
  stage_entries(staged[1], list, 1, chunks);
  cp_async_commit();
  for (int chunk = 0; chunk < chunks; ++chunk) {
    const std::uint32_t* entries = staged[chunk % 2];
    v_cells.fetch(raw[1], v_tile, entries);
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();
    if constexpr (Cells::kStaged) {
      k_cells.unpack(k_tile, raw[0]);
      __syncthreads();
    }

    // Scores: 4 tiles of 8 cells.
    float s[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      s[c][0] = s[c][1] = s[c][2] = s[c][3] = 0.0f;
    }
#pragma unroll
    for (int slice = 0; slice < kSliceCount; ++slice) {
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        std::uint32_t b[4];
        const int cell = pair * 16 + (lane & 7) + (lane >> 4) * 8;
        ldmatrix_x4(b, k_tile + swizzled(cell, 2 * slice + ((lane >> 3) & 1)));
        mma_16816(s[2 * pair], qa[slice], b[0], b[1]);
        mma_16816(s[2 * pair + 1], qa[slice], b[2], b[3]);
      }
    }

    // Mask, then the online softmax of this thread's two rows; a quad of lanes shares a row.
    float top_low = -INFINITY;
    float top_high = -INFINITY;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint2 bits = *reinterpret_cast<const uint2*>(entries + c * 8 + 2 * t);
      s[c][0] = (bits.x & bit_low) != 0 ? s[c][0] * scale_log2 : -INFINITY;
      s[c][1] = (bits.y & bit_low) != 0 ? s[c][1] * scale_log2 : -INFINITY;
      s[c][2] = (bits.x & bit_high) != 0 ? s[c][2] * scale_log2 : -INFINITY;
      s[c][3] = (bits.y & bit_high) != 0 ? s[c][3] * scale_log2 : -INFINITY;
      top_low = fmaxf(top_low, fmaxf(s[c][0], s[c][1]));
      top_high = fmaxf(top_high, fmaxf(s[c][2], s[c][3]));
    }
#pragma unroll
    for (int offset = 1; offset < 4; offset *= 2) {
      top_low = fmaxf(top_low, __shfl_xor_sync(0xffffffffu, top_low, offset));
      top_high = fmaxf(top_high, __shfl_xor_sync(0xffffffffu, top_high, offset));
    }
    const float new_low = fmaxf(max_low, top_low);
    const float new_high = fmaxf(max_high, top_high);
    // A row with no chosen cell so far keeps a maximum of -inf, its weights 0 and its sums as they
    // are.
    const float shift_low = new_low == -INFINITY ? 0.0f : new_low;
    const float shift_high = new_high == -INFINITY ? 0.0f : new_high;
    const float alpha_low = exp2f(max_low - shift_low);
    const float alpha_high = exp2f(max_high - shift_high);
    max_low = new_low;
    max_high = new_high;

    std::uint32_t pa[2][4];
    float part_low = 0.0f;
    float part_high = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const __half2 low = __floats2half2_rn(exp2f(s[c][0] - shift_low), exp2f(s[c][1] - shift_low));
      const __half2 high =
          __floats2half2_rn(exp2f(s[c][2] - shift_high), exp2f(s[c][3] - shift_high));
      part_low += __low2float(low) + __high2float(low);
      part_high += __low2float(high) + __high2float(high);
      pa[c / 2][(c % 2) * 2] = *reinterpret_cast<const std::uint32_t*>(&low);
      pa[c / 2][(c % 2) * 2 + 1] = *reinterpret_cast<const std::uint32_t*>(&high);
    }
    sum_low = sum_low * alpha_low + part_low;
    sum_high = sum_high * alpha_high + part_high;
    // Once the maxima settle the scales are exactly 1, and the products by them are skipped.
    if (__any_sync(0xffffffffu, alpha_low != 1.0f || alpha_high != 1.0f)) {
#pragma unroll
      for (int d = 0; d < kDim / 8; ++d) {
        acc[d][0] *= alpha_low;
        acc[d][1] *= alpha_low;
        acc[d][2] *= alpha_high;
        acc[d][3] *= alpha_high;
      }
    }

    __syncthreads();
    if (chunk + 1 < chunks) {
      k_cells.fetch(raw[0], k_tile, staged[(chunk + 1) % 2]);
    }
    stage_entries(staged[chunk % 2], list, chunk + 2, chunks);
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();
    if constexpr (Cells::kStaged) {
      v_cells.unpack(v_tile, raw[1]);
      __syncthreads();
    }

    // acc += weights . values: 2 slices of 16 cells, 16 pairs of 8-value tiles.
#pragma unroll
    for (int slice = 0; slice < 2; ++slice) {
#pragma unroll
      for (int pair = 0; pair < kDim / 16; ++pair) {
        std::uint32_t b[4];
        const int cell = slice * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        ldmatrix_x4_trans(b, v_tile + swizzled(cell, 2 * pair + (lane >> 4)));
        mma_16816(acc[2 * pair], pa[slice], b[0], b[1]);
        mma_16816(acc[2 * pair + 1], pa[slice], b[2], b[3]);
      }
    }
    __syncthreads();
  }
  cp_async_wait<0>();

#pragma unroll
  for (int offset = 1; offset < 4; offset *= 2) {
    sum_low += __shfl_xor_sync(0xffffffffu, sum_low, offset);
    sum_high += __shfl_xor_sync(0xffffffffu, sum_high, offset);
  }
  const int token_low = first + 2 * warp;
  const int token_high = token_low + 1;
  const int head = group * kGroup + g;
  const float inv_low = 1.0f / sum_low;
  const float inv_high = 1.0f / sum_high;
  // With no slot or no chosen cell a row's sum is 0, and its values come out 0 / 0, NaN.
  if (token_low < n) {
    float* row = out + (static_cast<std::int64_t>(token_low) * heads + head) * kDim + 2 * t;
#pragma unroll
    for (int d = 0; d < kDim / 8; ++d) {
      *reinterpret_cast<float2*>(row + d * 8) =
          make_float2(acc[d][0] * inv_low, acc[d][1] * inv_low);
    }
  }
  if (token_high < n) {
    float* row = out + (static_cast<std::int64_t>(token_high) * heads + head) * kDim + 2 * t;
#pragma unroll
    for (int d = 0; d < kDim / 8; ++d) {
      *reinterpret_cast<float2*>(row + d * 8) =
          make_float2(acc[d][2] * inv_high, acc[d][3] * inv_high);
    }
  }
}

} // namespace

bool attention_prefill_supported(int compute_capability, std::int64_t heads, std::int64_t kv_heads,
                                 std::int64_t dim) {
  return compute_capability >= 80 && kv_heads > 0 && heads == kv_heads * kGroup && dim == kDim;
}

std::int64_t attention_prefill_workspace_bytes(std::int64_t n, std::int64_t width,
                                               std::int64_t capacity) {
  const std::int64_t tiles = (n + kTile - 1) / kTile;
  return aligned(tiles * list_capacity(width, capacity) *
                 static_cast<std::int64_t>(sizeof(std::uint32_t))) +
         aligned(tiles * static_cast<std::int64_t>(sizeof(std::int32_t)));
}

namespace {

template <typename Cells>
Status launch_prefill(CudaBackend& backend, const TensorView& out, const TensorView& q,
                      Cells k_cells, Cells v_cells, const TensorView& k_cache,
                      const TensorView& slots, const TensorView& selected, const TensorView& counts,
                      float scale, const TensorView& workspace) {
  const std::int64_t n = q.shape()[0];
  const std::int64_t heads = q.shape()[1];
  const std::int64_t slot_count = k_cache.shape()[0];
  const std::int64_t capacity = k_cache.shape()[1];
  const std::int64_t kv_heads = k_cache.shape()[2];
  const std::int64_t width = selected.shape()[1];
  const std::int64_t tiles = (n + kTile - 1) / kTile;
  const std::int64_t list_cap = list_capacity(width, capacity);

  auto* lists = static_cast<std::uint32_t*>(workspace.data());
  auto* list_counts = reinterpret_cast<std::int32_t*>(
      static_cast<char*>(workspace.data()) +
      aligned(tiles * list_cap * static_cast<std::int64_t>(sizeof(std::uint32_t))));
  tile_union_kernel<<<static_cast<unsigned>(tiles), kUnionThreads, 0, backend.stream()>>>(
      lists, list_counts, static_cast<const std::int32_t*>(selected.data()),
      static_cast<const std::int32_t*>(counts.data()), width, static_cast<int>(n), list_cap,
      capacity);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());

  const float scale_log2 = static_cast<float>(static_cast<double>(scale) * kLog2E);
  const dim3 grid(static_cast<unsigned>(tiles), static_cast<unsigned>(kv_heads));
  attention_kernel<Cells><<<grid, kThreads, 0, backend.stream()>>>(
      static_cast<float*>(out.data()), static_cast<const float*>(q.data()), k_cells, v_cells,
      static_cast<const std::int32_t*>(slots.data()), lists, list_counts, static_cast<int>(n),
      static_cast<int>(heads), static_cast<int>(kv_heads), slot_count, capacity, list_cap,
      scale_log2);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace

Status attention_prefill_f16kv(CudaBackend& backend, const TensorView& out, const TensorView& q,
                               const TensorView& k_cache, const TensorView& v_cache,
                               const TensorView& slots, const TensorView& selected,
                               const TensorView& counts, float scale, const TensorView& workspace) {
  const auto kv_heads = static_cast<int>(k_cache.shape()[2]);
  return launch_prefill(backend, out, q,
                        F16Cells{static_cast<const __half*>(k_cache.data()), kv_heads},
                        F16Cells{static_cast<const __half*>(v_cache.data()), kv_heads}, k_cache,
                        slots, selected, counts, scale, workspace);
}

Status attention_prefill_q4kv(CudaBackend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k_cache, const TensorView& v_cache,
                              const TensorView& slots, const TensorView& selected,
                              const TensorView& counts, float scale, const TensorView& workspace) {
  const auto kv_heads = static_cast<int>(k_cache.shape()[2]);
  return launch_prefill(backend, out, q,
                        Q4Cells{static_cast<const std::uint8_t*>(k_cache.data()), kv_heads},
                        Q4Cells{static_cast<const std::uint8_t*>(v_cache.data()), kv_heads},
                        k_cache, slots, selected, counts, scale, workspace);
}

} // namespace cookillm::cuda
