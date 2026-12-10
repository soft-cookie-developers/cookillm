#pragma once

// Products of ggml block-quantized weights with more activation rows than ggml_matvec takes: the
// linear and expert layers of a prompt run. They take float activations and quantize them
// themselves, in the layout their kernels read.
//
// On CUDA these are llama.cpp's own matrix kernels, built from its unmodified sources
// (third_party/ggml): few-row MMQ, or MMQ, with the gate and up products fused into one MMQ where
// llama.cpp fuses them, each chosen as llama.cpp chooses it on the device. The results equal
// llama.cpp's bit for bit. Every count of rows these accept is above what ggml_matvec takes, where
// llama.cpp runs a matrix kernel too. On the host the products are ggml_matvec's on the q8_1 form
// of the activations, which agree to rounding.

#include "core/backend.hpp"
#include "core/ggml_type.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm {

// Whether the products handle `type`: ggml_matvec's types except IQ1_M, which llama.cpp has no
// matrix kernel for.
bool ggml_matmul_supports(GgmlType type);

// Whether the expert products handle `type`: all of ggml_matvec's types. On CUDA, IQ1_M runs
// through cookiLLM's own kernel (kernels/cuda/iq1_m_experts.hpp), which rounds its operands to f16
// as llama.cpp's cuBLAS fallback does but sums in float, so its results agree with llama.cpp's to
// rounding rather than bit for bit.
bool ggml_matmul_experts_supports(GgmlType type);

// Bytes of the workspace that ggml_matmul takes on the backend's device for n rows of activations
// and `rows` weight rows of `cols` values.
std::int64_t ggml_matmul_workspace_bytes(const Backend& backend, GgmlType type, std::int64_t n,
                                         std::int64_t rows, std::int64_t cols);

// out = in times the weights transposed:
//
//   weights    U8  [rows, row_bytes]       each row cols / ggml_block_size(type) blocks of `type`
//   in         F32 [n, cols]               cols a multiple of 256
//   out        F32 [n, rows]               rows may be spaced apart, for a block of the columns
//                                          of a wider output
//   workspace  U8  [ggml_matmul_workspace_bytes(backend, type, n, rows, cols)] or more
//
// n is more than ggml_matvec_max_cols(type, cols). The weights must be readable up to the end of
// their last row padded to a multiple of 512 values, with the padding zero, as llama.cpp
// allocates them (see ggml_matmul_padding_bytes).
Status ggml_matmul(Backend& backend, const TensorView& out, const TensorView& weights,
                   GgmlType type, const TensorView& in, const TensorView& workspace);

// Bytes of zeros after a matrix of `type` with rows of `cols` values, which the products read past
// its last row: up to a multiple of 512 values (llama.cpp's MATRIX_ROW_PADDING).
std::int64_t ggml_matmul_padding_bytes(GgmlType type, std::int64_t cols);

// Bytes of the workspace that ggml_matmul_glu takes: ggml_matmul's and room for the up product.
std::int64_t ggml_matmul_glu_workspace_bytes(const Backend& backend, GgmlType type, std::int64_t n,
                                             std::int64_t rows, std::int64_t cols);

// out = up * silu(gate), where gate and up are ggml_matmul's products of `in` with two matrices of
// the same shape, the first half of a SwiGLU feed-forward, run as llama.cpp runs it: one fused MMQ
// where it fuses them (whole tiles of rows, a type with a fused loader, enough tiles to fill the
// device), otherwise the two products and llama.cpp's SwiGLU kernel.
//
//   gate, up   U8  [rows, row_bytes]
//   in, out    as for ggml_matmul
//   workspace  U8  [ggml_matmul_glu_workspace_bytes(backend, type, n, rows, cols)] or more
Status ggml_matmul_glu(Backend& backend, const TensorView& out, const TensorView& gate,
                       const TensorView& up, GgmlType type, const TensorView& in,
                       const TensorView& workspace);

// Bytes of the workspace that ggml_matmul_experts takes.
std::int64_t ggml_matmul_experts_workspace_bytes(const Backend& backend, GgmlType type,
                                                 std::int64_t tokens, std::int64_t slots,
                                                 std::int64_t experts, std::int64_t rows,
                                                 std::int64_t cols);

// Products with experts chosen per token: out[t][s] = weights[ids[t][s]] times in[t][s % n_in].
//
//   weights    U8  [experts, rows, row_bytes]
//   in         F32 [tokens, n_in, cols]    n_in 1 (every expert of a token reads the same
//                                          activations) or slots
//   ids        I32 [tokens, slots]         each in [0, experts)
//   out        F32 [tokens, slots, rows]
//   workspace  U8  [ggml_matmul_experts_workspace_bytes(...)] or more
//
// tokens is more than ggml_matvec_experts_max_tokens(type). The ids are not checked: they live on
// the device. The weights are padded as for ggml_matmul.
Status ggml_matmul_experts(Backend& backend, const TensorView& out, const TensorView& weights,
                           GgmlType type, const TensorView& in, const TensorView& ids,
                           const TensorView& workspace);

// Bytes of the workspace that ggml_matmul_experts_glu takes.
std::int64_t ggml_matmul_experts_glu_workspace_bytes(const Backend& backend, GgmlType type,
                                                     std::int64_t tokens, std::int64_t slots,
                                                     std::int64_t experts, std::int64_t rows,
                                                     std::int64_t cols);

// out[t][s] = up * silu(gate) of the experts ids[t][s] chooses, run as llama.cpp runs it, as
// ggml_matmul_glu does for ggml_matmul.
//
//   gate, up   U8  [experts, rows, row_bytes]
//   in, ids, out  as for ggml_matmul_experts
//   workspace  U8  [ggml_matmul_experts_glu_workspace_bytes(...)] or more
Status ggml_matmul_experts_glu(Backend& backend, const TensorView& out, const TensorView& gate,
                               const TensorView& up, GgmlType type, const TensorView& in,
                               const TensorView& ids, const TensorView& workspace);

} // namespace cookillm
