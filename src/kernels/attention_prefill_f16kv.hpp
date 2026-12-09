#pragma once

// Attention for a run of one sequence's tokens over that sequence's F16 or q4_0 cache, each token
// reading only the cells qsa_select chose for it, on tensor cores.
//
// The run is cut into tiles of kAttentionPrefillTileTokens consecutive tokens. A first kernel
// merges the tile's lists into one ordered list of the cells any of its tokens chose, each with a
// bit per token that chose it. The attention kernel then takes one tile and one key/value head per
// CUDA block, the tile's tokens times the head's query heads as the rows of its products. It
// gathers the listed cells' keys and values into shared memory a chunk at a time, multiplies on
// tensor cores with float16 operands and float32 sums, and keeps an online softmax per row, a cell
// a row's token did not choose weighing zero. Only listed cells are read, so the work follows the
// selection rather than the length of the context, and the gather is the one place that knows the
// cache's format.
//
// Every input is read on the device, the sequence's slot included, so a recorded step replays at
// any position.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm {

// Tokens per tile, the query heads of one key/value head, and the head size the kernel is built
// for.
inline constexpr std::int64_t kAttentionPrefillTileTokens = 8;
inline constexpr std::int64_t kAttentionPrefillGroup = 8;
inline constexpr std::int64_t kAttentionPrefillDim = 256;

// True when `backend` runs the kernel for `heads` query heads over `kv_heads` key and value heads
// of `dim` values: kAttentionPrefillGroup query heads per key/value head and heads of
// kAttentionPrefillDim values, on CUDA devices of compute capability 8.0 and up.
bool attention_prefill_supported(const Backend& backend, std::int64_t heads, std::int64_t kv_heads,
                                 std::int64_t dim);

// Bytes of workspace attention_prefill_f16kv takes on `backend` for `n` tokens choosing up to
// `width` cells each from a cache of `capacity` cells per sequence.
std::int64_t attention_prefill_workspace_bytes(const Backend& backend, std::int64_t n,
                                               std::int64_t width, std::int64_t capacity);

// out[t][h] = softmax over the cells c that row t selected of (q[t][h] . K[c] * scale) applied
// to V[c], with K and V from slot slots[0], key/value head h / (heads / kv_heads).
//
//   out, q     F32 [n, heads, dim], contiguous
//   k_cache    F16 [slots, capacity, kv_heads, dim], and v_cache the same
//   slots      I32 [n]: only slots[0] is read; a slot outside the cache gives NaN rows
//   selected   I32 [n, width]: each row's cells in increasing order, then unspecified values
//              (qsa_select's lists); cells outside the cache are skipped
//   counts     I32 [n]: how many cells each row selected, at least one and at most width
//   workspace  U8 [attention_prefill_workspace_bytes(backend, n, width, capacity)], on
//              the device
Status attention_prefill_f16kv(Backend& backend, const TensorView& out, const TensorView& q,
                               const TensorView& k_cache, const TensorView& v_cache,
                               const TensorView& slots, const TensorView& selected,
                               const TensorView& counts, float scale, const TensorView& workspace);

// attention_prefill_f16kv over q4_0 caches (kernels/kv_q4_0.hpp), U8 [slots, capacity, kv_heads,
// q4_0_bytes(dim)], with the same arguments and workspace. The gather dequantizes only the listed
// cells, to float16. q is turned as the keys are, and out comes out turned as the values are.
Status attention_prefill_q4kv(Backend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k_cache, const TensorView& v_cache,
                              const TensorView& slots, const TensorView& selected,
                              const TensorView& counts, float scale, const TensorView& workspace);

} // namespace cookillm
