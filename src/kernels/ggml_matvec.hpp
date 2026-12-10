#pragma once

// Products of ggml block-quantized weights, as a GGUF file stores them, with a few activation
// vectors: the decode path's linear layers and expert layers. Activations are first quantized to
// q8_1 (quantize_q8_1), once for every product that reads them.
//
// On CUDA the results equal llama.cpp's matrix-vector kernels (MMVQ) bit for bit, for every block
// type, column count and token count this API accepts: those are the counts llama.cpp itself runs
// through MMVQ on an RTX 3090, and larger batches belong to a matrix kernel. On the host the
// products are computed from the dequantized weights in double, which agrees to rounding.

#include "core/backend.hpp"
#include "core/ggml_type.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm {

// Bytes of one q8_1 block, which holds 32 values: binary16 d, binary16 d * sum(q), 32 int8 q.
inline constexpr std::int64_t kQ8_1BlockBytes = 36;

// Activations to q8_1, per block of 32 values: d = max|x| / 127, q = round(x / d), or all zeros
// for a block of zeros.
//
//   in   F32 [rows, cols]                 cols a multiple of 32
//   out  U8  [rows, cols / 32 * 36]
Status quantize_q8_1(Backend& backend, const TensorView& out, const TensorView& in);

// Ok when `q8` is on the backend's device, contiguous and fits the q8_1 form of F32 [rows, cols]
// activations: U8 [rows, cols / 32 * 36], cols a multiple of 32. For the kernels that also write
// the q8_1 form of what they produce.
Status check_q8_1_output(const Backend& backend, const TensorView& q8, std::int64_t rows,
                         std::int64_t cols, const char* kernel, const char* name);

// Whether the products handle `type`: the block formats of the Qwen4 GGUF checkpoint, Q8_0, Q4_K,
// Q5_K, Q6_K, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS.
bool ggml_matvec_supports(GgmlType type);

// The most activation columns ggml_matvec takes for weights of `type` with `cols` columns: 8, or
// fewer for the types for which llama.cpp switches to its few-row matrix kernel sooner on rows of
// at least 2048 values.
int ggml_matvec_max_cols(GgmlType type, std::int64_t cols);

// out = in times the weights transposed:
//
//   weights  U8  [rows, row_bytes]          each row cols / ggml_block_size(type) blocks of `type`
//   in       U8  [n, cols / 32 * 36]        n columns of q8_1 activations
//   out      F32 [n, rows]
//
// n is at most ggml_matvec_max_cols(type, cols). All must be contiguous and on the backend's
// device. On CUDA, for n up to 4 each column equals its one-column product bit for bit; from 5
// columns llama.cpp's kernel runs on fewer warps and adds in another order.
Status ggml_matvec(Backend& backend, const TensorView& out, const TensorView& weights,
                   GgmlType type, const TensorView& in);

// out = up * silu(gate), where gate and up are ggml_matvec's products of the same activations with
// `gate` and `up`, two weight matrices of the same shape: the first half of a SwiGLU feed-forward.
// On CUDA this is llama.cpp's fused kernel for one column and equals its separate products and
// SwiGLU for more, bit for bit.
//
//   gate, up  U8  [rows, row_bytes]
//   in        U8  [n, cols / 32 * 36]
//   out       F32 [n, rows]
Status ggml_matvec_glu(Backend& backend, const TensorView& out, const TensorView& gate,
                       const TensorView& up, GgmlType type, const TensorView& in);

// The most tokens ggml_matvec_experts takes for weights of `type`.
int ggml_matvec_experts_max_tokens(GgmlType type);

// Products with experts chosen per token: out[t][s] = weights[ids[t][s]] times in[t][s % n_in],
// zeros where ids[t][s] is negative.
//
//   weights  U8  [experts, rows, row_bytes]
//   in       U8  [tokens, n_in, cols / 32 * 36]   n_in divides slots: 1 when every expert of a
//                                                 token reads the same activations
//   ids      I32 [tokens, slots]                  each below `experts`
//   out      F32 [tokens, slots, rows]
//
// tokens is at most ggml_matvec_experts_max_tokens(type). The ids are not checked against
// `experts`: they live on the device. On CUDA one token is llama.cpp's kernel, bit for bit, and
// several tokens run as several one-token products, so each token's result equals its one-token
// product (llama.cpp's several-token kernel adds in another order).
Status ggml_matvec_experts(Backend& backend, const TensorView& out, const TensorView& weights,
                           GgmlType type, const TensorView& in, const TensorView& ids);

// out[t][s] = up * silu(gate) of the experts ids[t][s] chooses, as ggml_matvec_glu does for
// ggml_matvec_experts: llama.cpp's fused expert kernel for one token, bit for bit, and several
// one-token products for several tokens. Zeros where ids[t][s] is negative.
//
//   gate, up  U8  [experts, rows, row_bytes]
//   in, ids, out  as for ggml_matvec_experts
Status ggml_matvec_experts_glu(Backend& backend, const TensorView& out, const TensorView& gate,
                               const TensorView& up, GgmlType type, const TensorView& in,
                               const TensorView& ids);

} // namespace cookillm
