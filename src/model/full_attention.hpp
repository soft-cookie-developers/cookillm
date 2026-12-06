#pragma once

// A full attention layer of Qwen3.5 in decode: one new token per sequence, attending to its own
// cached keys and values.
//
//   q, gate = per head halves of q_proj(x); k = k_proj(x); v = v_proj(x)
//   q, k    = rope(q_norm(q)), rope(k_norm(k))
//   cache  <- k, v
//   out     = o_proj(attention(q, cache) * sigmoid(gate))

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/checkpoint.hpp"
#include "io/model_config.hpp"
#include "kernels/linear.hpp"
#include "kernels/rope.hpp"

#include <cstdint>
#include <string>

namespace cookillm {

struct FullAttention {
  Int4Linear q_proj; // hidden to heads * 2 * head_dim: each head's query, then its gate
  Int4Linear k_proj;
  Int4Linear v_proj;
  Int4Linear o_proj;
  TensorView q_norm; // BF16 [head_dim], applied as 1 + w
  TensorView k_norm;
  std::int64_t heads = 0;
  std::int64_t kv_heads = 0;
  std::int64_t head_dim = 0;
  float eps = 0.0f;
  RopeTable rope;
};

// One layer's paged cache: k and v BF16 [blocks, block_size, kv_heads, head_dim].
struct KvCacheLayer {
  TensorView k;
  TensorView v;
};

// The device tensors that describe one decode step of a batch of sequences.
struct DecodeBatch {
  TensorView positions;    // I32 [seqs, 3], the new token's position on each mrope axis
  TensorView slots;        // I32 [seqs], the cache slot the new token's key and value go to
  TensorView block_tables; // I32 [seqs, max_blocks]
  TensorView context_lens; // I32 [seqs], tokens to attend to, the new one included
};

// The rope table for `config`'s rotary dims, theta and mrope sections.
Result<RopeTable> rope_table_for(const TextConfig& config);

// Loads the attention layer under `prefix`, for example "model.language_model.layers.3.self_attn",
// with the shapes of `config`. Weights stay in `weights`; checkpoint tensors pass through
// `staging`, which is given back.
Result<FullAttention> load_full_attention(Backend& backend, DeviceArena& weights,
                                          DeviceArena& staging, const ShardedCheckpoint& checkpoint,
                                          const std::string& prefix, const TextConfig& config);

// A zeroed cache of `blocks` blocks for one layer of `attention`, from `arena`.
Result<KvCacheLayer> create_kv_cache_layer(Backend& backend, DeviceArena& arena,
                                           const FullAttention& attention, std::int64_t blocks,
                                           std::int64_t block_size);

// One decode step runs in three stages, which full_attention_decode chains: project, attend and
// output. Tests call them one at a time to check each against reference inputs.

// The projected tensors of one decode step, each token's row ready for attention.
struct AttentionProjections {
  TensorView q;    // BF16 [seqs, heads, head_dim], after q_norm and RoPE
  TensorView gate; // BF16 [seqs * heads, head_dim], rows may be spaced
  TensorView k;    // BF16 [seqs, kv_heads, head_dim], after k_norm and RoPE
  TensorView v;    // BF16 [seqs, kv_heads, head_dim]
};

// Projects in (BF16 [seqs, hidden]) to q, gate, k and v at `positions` (I32 [seqs, 3]). The
// tensors live in `scratch`, which the caller gives back once the step is done.
Result<AttentionProjections> full_attention_project(Backend& backend, const TensorView& in,
                                                    const FullAttention& attention,
                                                    const TensorView& positions,
                                                    DeviceArena& scratch);

// Writes the step's k and v to `cache`, attends each sequence's q to its cached tokens, and gates
// the result: gated (BF16 [seqs, heads, head_dim]) = attention(q, cache) * sigmoid(gate).
Status full_attention_attend(Backend& backend, const TensorView& gated,
                             const AttentionProjections& projections,
                             const FullAttention& attention, const KvCacheLayer& cache,
                             const DecodeBatch& batch);

// out (BF16 [seqs, hidden]) = o_proj(gated), with gated viewed as [seqs, heads * head_dim].
Status full_attention_output(Backend& backend, const TensorView& out, const TensorView& gated,
                             const FullAttention& attention, DeviceArena& scratch);

// out (BF16 [seqs, hidden]) = the layer applied to in (BF16 [seqs, hidden]), one new token per
// sequence; the new keys and values are written to `cache` first. Intermediate memory comes from
// `scratch` and is given back before returning.
Status full_attention_decode(Backend& backend, const TensorView& out, const TensorView& in,
                             const FullAttention& attention, const KvCacheLayer& cache,
                             const DecodeBatch& batch, DeviceArena& scratch);

} // namespace cookillm
