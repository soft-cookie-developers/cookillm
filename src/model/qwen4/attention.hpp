#pragma once

// A full attention block of Qwen4 in decode, as llama.cpp's qwen4exp graph computes it:
//
//   q, gate  = attn_q(x)                 per head: head_dim query values, then head_dim gate values
//   k, v     = attn_k(x), attn_v(x)
//   q, k     = rms_norm per head, then rotary embedding of the first rotary_dim values
//   out      = attn_output(attention(q, cached k and v) * sigmoid(gate))
//
// Attention reads the cached positions the block's indexer selects (kernels/qsa_indexer.hpp):
// every position while the sequence holds at most indexer_top_k / compress_ratio complete blocks of
// compress_ratio positions, and past that the best-scoring blocks plus the newest positions.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/gguf_checkpoint.hpp"
#include "model/qwen4/config.hpp"
#include "model/qwen4/linear.hpp"
#include "model/qwen4/step.hpp"

#include <cstdint>
#include <vector>

namespace cookillm::qwen4 {

// The norms of the indexer that picks the positions a query reads; its projections are part of
// Attention::kv_index.
struct Indexer {
  TensorView q_norm; // F32 [1, indexer_dim]
  TensorView k_norm; // F32 [1, indexer_dim]
};

struct Attention {
  Matrix q; // hidden to heads * 2 * head_dim
  // The products of the same activations: hidden to the key (kv_heads * head_dim), the value (as
  // wide), the indexer key (indexer_dim) and the indexer query (indexer_heads * indexer_dim), in
  // that order, stacked so that each stack holds the consecutive ones that share a type. The
  // trunk's layers keep all four in one type, one stack; the MTP block's are Q4_K and BF16, two.
  std::vector<Matrix> kv_index;
  Matrix o;          // heads * head_dim to hidden
  TensorView q_norm; // F32 [1, head_dim]
  TensorView k_norm; // F32 [1, head_dim]
  Indexer indexer;
  bool prefill = false; // the backend runs attention_prefill_f16kv for these heads
};

// How the key and value cache and the indexer cache hold their values: float16, or llama.cpp's
// q4_0 blocks (kernels/kv_q4_0.hpp), whose keys and values are turned by a Walsh-Hadamard
// transform before rounding.
enum class KvFormat { kF16, kQ4_0 };

// The key and value cache, and the indexer's raw and pooled keys, per sequence slot. A U8 cache is
// q4_0.
struct AttentionCache {
  TensorView k;     // F16 [slots, capacity, kv_heads, head_dim] or U8 [.., q4_0_bytes(head_dim)]
  TensorView v;     // as k
  TensorView index; // F16 [slots, capacity, 2, indexer_dim] or U8 [.., q4_0_bytes(indexer_dim)]
};

// Scratch bytes attention_decode() takes per row beyond the main attention's, for a cache of
// `capacity` positions: the indexer's keys, query, scores and selection.
std::size_t indexer_scratch_bytes(const Config& config, std::int64_t capacity);

// Scratch bytes attention_decode() takes for a long run of up to `n` rows beyond the rest: the
// workspace of attention_prefill_f16kv, or 0 when a step of `n` rows has no long run.
std::size_t attention_prefill_scratch_bytes(const Backend& backend, const Config& config,
                                            std::int64_t n, std::int64_t capacity);

// The most workspace the products of `layer` take from scratch for n rows (linear.hpp).
std::int64_t attention_linear_workspace_bytes(const Backend& backend, const Attention& layer,
                                              std::int64_t n);

Result<Attention> load_attention(Backend& backend, DeviceArena& arena,
                                 const GgufCheckpoint& checkpoint, int layer, const Config& config);

Result<AttentionCache> create_attention_cache(Backend& backend, DeviceArena& arena,
                                              const Config& config, std::int64_t slots,
                                              std::int64_t capacity, KvFormat format);

std::size_t attention_cache_bytes(const Config& config, std::int64_t slots, std::int64_t capacity,
                                  KvFormat format);

// out (F32 [n, hidden]) = the block applied to x (F32 [n, hidden]); `q8` is x's q8_1 form. Writes
// each token's key and value at its position first. Where layer.prefill, the step's long runs
// attend by attention_prefill_f16kv (or _q4kv), a run at a time, and its other rows row by row.
// Over a q4_0 cache the queries are turned as the keys are, and the result turned back as the
// values were, before the gate.
Status attention_decode(Backend& backend, DeviceArena& scratch, const TensorView& out,
                        const TensorView& x, const TensorView& q8, const Attention& layer,
                        const AttentionCache& cache, const Step& step, const Config& config);

} // namespace cookillm::qwen4
