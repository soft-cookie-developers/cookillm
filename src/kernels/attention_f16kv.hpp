#pragma once

// Decode attention over a float16 key/value cache, as llama.cpp runs it with an f16 cache: keys
// and values are rounded to binary16 when written, scores and the softmax run in float32. Each
// sequence owns a slot of the cache, which holds its tokens at their positions.
//
//   cache  F16 [slots, capacity, kv_heads, head_dim], one for keys and one for values

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm {

// Writes the new keys and values: cache[slots[t], positions[t]] = k[t] and v[t], rounded to
// binary16.
//
//   k, v       F32 [n, kv_heads, head_dim], contiguous
//   slots      I32 [n], positions I32 [n]
Status write_kv_f16(Backend& backend, const TensorView& k_cache, const TensorView& v_cache,
                    const TensorView& k, const TensorView& v, const TensorView& slots,
                    const TensorView& positions);

// out[t][h] = softmax over p <= positions[t] of (q[t][h] . K[p] * scale) applied to V[p], with K
// and V from slot slots[t], kv head h / (heads / kv_heads).
//
//   q    F32 [n, heads, head_dim], contiguous
//   out  F32 [n, heads, head_dim], contiguous
//
// head_dim is a multiple of 32 and at most kMaxAttentionHeadDim.
inline constexpr std::int64_t kMaxAttentionHeadDim = 256;
Status attention_decode_f16kv(Backend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k_cache, const TensorView& v_cache,
                              const TensorView& slots, const TensorView& positions, float scale);

} // namespace cookillm
