#pragma once

// A full attention block of Qwen4 in decode, as llama.cpp's qwen4exp graph computes it:
//
//   q, gate  = attn_q(x)                 per head: head_dim query values, then head_dim gate values
//   k, v     = attn_k(x), attn_v(x)
//   q, k     = rms_norm per head, then rotary embedding of the first rotary_dim values
//   out      = attn_output(attention(q, cached k and v) * sigmoid(gate))
//
// The checkpoint's indexer picks, past indexer_top_k cached tokens, which compressed blocks of
// the cache each query attends to. Below that budget every cached token is picked, so attending
// to the whole cache is the same computation; this block attends to the whole cache and refuses
// longer sequences until the indexer selection is in place.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/gguf_checkpoint.hpp"
#include "model/qwen4/config.hpp"
#include "model/qwen4/linear.hpp"
#include "model/qwen4/step.hpp"

#include <cstdint>

namespace cookillm::qwen4 {

struct Attention {
  Matrix q;          // hidden to heads * 2 * head_dim
  Matrix k;          // hidden to kv_heads * head_dim
  Matrix v;          // hidden to kv_heads * head_dim
  Matrix o;          // heads * head_dim to hidden
  TensorView q_norm; // F32 [1, head_dim]
  TensorView k_norm; // F32 [1, head_dim]
};

// The f16 key and value cache, per sequence slot.
struct AttentionCache {
  TensorView k; // F16 [slots, capacity, kv_heads, head_dim]
  TensorView v; // F16 [slots, capacity, kv_heads, head_dim]
};

// The longest sequence the whole-cache attention computes as the checkpoint does: the indexer
// keeps every cached token up to its budget, plus the tokens of the incomplete block it always
// keeps.
std::int64_t max_dense_tokens(const Config& config);

Result<Attention> load_attention(Backend& backend, DeviceArena& arena,
                                 const GgufCheckpoint& checkpoint, int layer, const Config& config);

Result<AttentionCache> create_attention_cache(Backend& backend, DeviceArena& arena,
                                              const Config& config, std::int64_t slots,
                                              std::int64_t capacity);

std::size_t attention_cache_bytes(const Config& config, std::int64_t slots, std::int64_t capacity);

// out (F32 [n, hidden]) = the block applied to x (F32 [n, hidden]); `q8` is x's q8_1 form. Writes
// each token's key and value at its position first.
Status attention_decode(Backend& backend, DeviceArena& scratch, const TensorView& out,
                        const TensorView& x, const TensorView& q8, const Attention& layer,
                        const AttentionCache& cache, const Step& step, const Config& config);

} // namespace cookillm::qwen4
