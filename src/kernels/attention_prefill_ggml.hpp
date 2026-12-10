#pragma once

// Attention for a run of one sequence's tokens over that sequence's F16 cache, each token
// attending to the cells qsa_select chose for it, by llama.cpp's flash-attention kernels
// (fattn.cu, vendored unmodified in third_party/ggml).
//
// llama.cpp's qwen4exp graph runs prompt attention the same way: build_qsa_sel turns the indexer's
// choice into an F16 mask over the cache's cells, 0 on the chosen cells and -inf elsewhere, and
// build_attn_qsa passes it to ggml_flash_attn_ext with the number of cells a token may choose.
// Here the mask is made from qsa_select's lists, and the rest is llama.cpp's: the choice of kernel
// and tile widths, stream-k, and, once the cache is long enough, the gather of only the chosen
// cells of each tile of tokens.
//
// llama.cpp picks its tensor-core kernel (fattn-mma-f16) for two or more tokens on NVIDIA GPUs of
// compute capability 7.5 and up; those are the devices and runs this takes.
//
// cookiLLM's prompt attention is attention_prefill_f16kv; this is its reference in the gpu tests
// and the bench, and the path to fall back to.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm {

// The fewest tokens a run takes: with one token llama.cpp runs another kernel.
inline constexpr std::int64_t kAttentionPrefillGgmlMinTokens = 2;

// The cells the kernel reads for a run whose last position is end - 1, in a cache of `capacity`
// cells, as llama.cpp's cache sizes its view (llama_kv_cache::get_n_kv): end rounded up to a
// multiple of 256, at least 256 and at most `capacity`.
std::int64_t attention_prefill_ggml_cells(std::int64_t end, std::int64_t capacity);

// The most cells a token of the run may choose, as llama.cpp's graph tells the kernel
// (build_inp_kpool's n_sel): the tail of an unfinished block of `ratio` cells, plus whole blocks up
// to `top_k` cells or as many as llama.cpp's block list holds once the run is placed, whichever is
// fewer. The kernel decides from it whether to gather the chosen cells.
std::int64_t attention_prefill_ggml_selection_max(std::int64_t end, std::int64_t top_k, int ratio);

// True when `backend` runs the kernel for `heads` query heads over `kv_heads` key and value
// heads of `dim` values.
bool attention_prefill_ggml_supported(Backend& backend, std::int64_t heads, std::int64_t kv_heads,
                                      std::int64_t dim);

// Bytes of workspace attention_prefill_ggml takes for `n` tokens over `cells` cells.
std::int64_t attention_prefill_ggml_workspace_bytes(Backend& backend, std::int64_t n,
                                                    std::int64_t heads, std::int64_t kv_heads,
                                                    std::int64_t dim, std::int64_t cells,
                                                    std::int64_t selection_max);

// out[t] = softmax(scale * q[t] . k[c] over the cells c that row t selected) . v, for rows
// 0 to n - 1 of one sequence, its cell c holding position c.
//
//   out            F32 [n, heads, dim]
//   q              F32 [n, heads, dim]
//   k, v           F16 [capacity, kv_heads, dim]: the sequence's cache
//   cells          attention_prefill_ggml_cells(end, capacity), end being the run's last position +
//   1 selected       I32 [n, width]: each row's cells, then unspecified values (qsa_select) counts
//   I32 [n]: how many cells each row selected, each below `cells` selection_max
//   attention_prefill_ggml_selection_max(end, ...) workspace      U8
//   [attention_prefill_ggml_workspace_bytes(...)], on the device
//
// The cache's first `cells` cells must hold finite values, written or not: a cell a row does not
// select weighs zero only then.
Status attention_prefill_ggml(Backend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k, const TensorView& v, std::int64_t cells,
                              const TensorView& selected, const TensorView& counts, float scale,
                              std::int64_t selection_max, const TensorView& workspace);

} // namespace cookillm
