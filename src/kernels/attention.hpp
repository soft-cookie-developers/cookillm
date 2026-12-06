#pragma once

// Decode attention over a paged KV cache: each sequence in a batch has one new query token and
// reads the keys and values of all its tokens so far, stored in fixed-size blocks.
//
// Cache layout, one per layer: k and v each BF16 [blocks, block_size, kv_heads, head_dim],
// contiguous. A sequence's block table lists the blocks that hold its tokens in order; token i of
// the sequence is at block block_table[i / block_size], offset i % block_size. A token's slot is
// block * block_size + offset.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm {

// The largest head_dim paged_attention_decode supports: one CUDA thread per value of a head.
inline constexpr std::int64_t kMaxAttentionHeadDim = 1024;

// Writes token t's key and value into slot slots[t] of the cache. A negative slot marks padding
// and is skipped. Slots must be below blocks * block_size; on CUDA, where slots are not visible
// to the host, a larger slot is skipped rather than written out of bounds.
//
//   k, v              BF16 [tokens, kv_heads, head_dim], values within a head adjacent
//   k_cache, v_cache  BF16 [blocks, block_size, kv_heads, head_dim], contiguous
//   slots             I32 [tokens], contiguous
Status write_kv_cache(Backend& backend, const TensorView& k_cache, const TensorView& v_cache,
                      const TensorView& k, const TensorView& v, const TensorView& slots);

// out[s][h] = softmax(q[s][h] . K^T * scale) V over the first context_lens[s] tokens of sequence
// s, with K and V from the cache heads that query head h reads: heads / kv_heads query heads share
// each cache head. Scores, softmax and sums are float32; out is rounded to bf16 once.
//
//   out           BF16 [seqs, heads, head_dim], contiguous
//   q             BF16 [seqs, heads, head_dim], contiguous
//   block_tables  I32 [seqs, max_blocks], contiguous
//   context_lens  I32 [seqs], each from 1 to max_blocks * block_size
//
// The host reports a context length outside that range, or a block outside the cache, as
// kOutOfRange. On CUDA, where those values are not visible to the host, such a sequence gets NaN
// heads instead of reads outside the table or the cache.
Status paged_attention_decode(Backend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k_cache, const TensorView& v_cache,
                              const TensorView& block_tables, const TensorView& context_lens,
                              float scale);

} // namespace cookillm
