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
//   k, v       F32 [n, kv_heads, head_dim]; only the values of a head need be adjacent, so each
//              may be some heads of a wider projection
//   slots      I32 [n], positions I32 [n]
Status write_kv_f16(Backend& backend, const TensorView& k_cache, const TensorView& v_cache,
                    const TensorView& k, const TensorView& v, const TensorView& slots,
                    const TensorView& positions);

inline constexpr std::int64_t kMaxAttentionHeadDim = 256;

// The ranges of positions a decode row's context is split into on CUDA, each summed by its own
// CUDA block before the ranges are merged.
inline constexpr std::int64_t kAttentionSplits = 32;

// Bytes of the workspace attention_decode_f16kv takes for n tokens of `heads` heads of head_dim
// values: one partial sum per range of every row.
std::int64_t attention_decode_workspace_bytes(std::int64_t n, std::int64_t heads,
                                              std::int64_t head_dim);

// out[t][h] = softmax over p <= positions[t] of (q[t][h] . K[p] * scale) applied to V[p], with K
// and V from slot slots[t], kv head h / (heads / kv_heads).
//
//   q          F32 [n, heads, head_dim], contiguous
//   out        F32 [n, heads, head_dim], contiguous
//   workspace  U8 [attention_decode_workspace_bytes(n, heads, head_dim)] or more, on the
//              backend's device and 4-byte aligned; its contents are scratch
//   selected   I32 [n, width] and counts I32 [n], or two empty views: when given, row t reads only
//              the counts[t] positions selected[t][0 .. counts[t]), each at most positions[t] and
//              counts[t] at most width (a sparse attention's selection), instead of 0 to
//              positions[t]
//
// head_dim is a multiple of 32 and at most kMaxAttentionHeadDim.
Status attention_decode_f16kv(Backend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k_cache, const TensorView& v_cache,
                              const TensorView& slots, const TensorView& positions, float scale,
                              const TensorView& workspace,
                              const TensorView& selected = TensorView(),
                              const TensorView& counts = TensorView());

} // namespace cookillm
