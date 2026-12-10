#pragma once

// The indexer of block-pooled sparse attention (QSA in llama.cpp's qwen4exp graph): which cached
// positions a full-attention layer reads once the context outgrows the indexer's budget.
//
// The context of a sequence is cut into blocks of `ratio` consecutive positions. Each position
// stores a raw indexer key; when a block is complete, the mean of its raw keys, RMS-normed and
// rotated to the block's first position, becomes the block's pooled key. A query scores every
// complete block by the sum over its indexer heads of relu(q_h . pooled) * weight, and attention
// reads the positions of the `top_k / ratio` blocks with the highest scores plus the newest
// positions that do not yet form a block.
//
// The indexer cache holds, per slot and position, the raw key and, in the last position of a
// complete block, the block's pooled key:
//
//   cache  F16 [slots, capacity, 2, dim]       [..][0] raw key, [..][1] pooled key
//          or U8 [slots, capacity, 2, q4_0_bytes(dim)], each key in q4_0 blocks (kernels/q4_0.hpp)
//
// The q4_0 cache is llama.cpp's indexer cache with -ctk q4_0: the keys are rounded as they are
// stored, with no rotation, and a block is pooled from its members as the cache holds them.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm {

// The indexer width the scoring takes: llama.cpp's vector kernel gives each of a warp's 32 lanes 4
// values of a head.
inline constexpr std::int64_t kQsaIndexerDim = 128;

// The size of a key the indexer cache holds.
std::int64_t qsa_key_size(const TensorView& cache);

// Writes each token's raw key (F32 [n, dim], whose rows may be spaced apart, as some columns of a
// wider projection) at its slot and position, rounded to the cache's format. A token
// whose position p completes a block ((p + 1) % ratio == 0) also pools the block's raw keys as
// llama.cpp does: ((k0 + k1) + k2) + ... in position order, times 1 / ratio, then rms_norm_f32
// with `norm` (F32 [1, dim]) and eps, then rope_neox_f32 over rotary_dim values with `base` at the
// block's first position, and stores the result, rounded to the cache's format, as the block's
// pooled key. The members are read as the cache holds them.
//
// The block's earlier positions hold their raw keys from earlier calls, or are rows of this call:
// rows that share a slot are adjacent, in order of consecutive positions.
Status qsa_write_keys(Backend& backend, const TensorView& cache, const TensorView& keys,
                      const TensorView& slots, const TensorView& positions, const TensorView& norm,
                      float eps, int ratio, std::int64_t rotary_dim, float base);

// The most positions a row selects: top_k / ratio blocks and up to ratio - 1 newest positions.
std::int64_t qsa_selection_width(std::int64_t top_k, int ratio);

// Bytes of the workspace qsa_select takes for n tokens and a cache of `capacity` positions. It
// holds, as 4-byte words: each row's block scores (capacity / ratio), then each row's radix
// histograms (kQsaSelectHistogramWords), then for each row and each chunk of kQsaSelectChunk
// scores two counts (kernels/cuda/qsa_indexer.cu splits a row's pick across its chunks).
std::int64_t qsa_select_workspace_bytes(std::int64_t n, std::int64_t capacity, int ratio);
inline constexpr std::int64_t kQsaSelectChunk = 1024;
inline constexpr std::int64_t kQsaSelectHistogramWords = 4 * 256; // four 8-bit radix passes
inline constexpr std::int64_t qsa_select_chunks(std::int64_t capacity, int ratio) {
  return (capacity / ratio + kQsaSelectChunk - 1) / kQsaSelectChunk;
}

// The positions row t of attention reads, for the indexer query q[t] (F32 [n, heads, dim], dim =
// kQsaIndexerDim, normed and rotated) at slot slots[t] and position p = positions[t]:
//
//   - with at most top_k / ratio complete blocks ((p + 1) / ratio), every position 0 to p;
//   - otherwise the positions of the top_k / ratio blocks of highest score, in block order, then
//     the (p + 1) % ratio newest positions in order. score[b] = sum over heads h, in order, of
//     relu(q_h . pooled_b) * weight, each dot product summed as llama.cpp's
//     lightning_indexer_kernel_vec sums it, so the scores are the same floats. Among blocks with
//     the same score at the cut, the lower block wins.
//
//   selected   I32 [n, qsa_selection_width(top_k, ratio)]: the positions, then unspecified values
//   counts     I32 [n]: how many positions row t selects
//   workspace  U8 [qsa_select_workspace_bytes(n, capacity, ratio)] or more, 4-byte aligned
Status qsa_select(Backend& backend, const TensorView& selected, const TensorView& counts,
                  const TensorView& q, const TensorView& cache, const TensorView& slots,
                  const TensorView& positions, int ratio, std::int64_t top_k, float weight,
                  const TensorView& workspace);

} // namespace cookillm
