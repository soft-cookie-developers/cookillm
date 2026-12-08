#pragma once

// Dequantizing packed integer weights into F32, for checking quantized GEMMs against a plain
// matmul and for inspecting weights.

#include "core/backend.hpp"
#include "core/ggml_type.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm {

// Symmetric int4 weights in the compressed-tensors pack-quantized layout, to F32:
//
//   packed  I32 [rows, cols / 8]           column j of a row sits in bits 4 * (j % 8) of word j /
//   8,
//                                          stored as q + 8 so q is in [-8, 7]
//   scales  F16 [rows, cols / group_size]  one scale per group of columns
//   out     F32 [rows, cols]               out[r][j] = q[r][j] * scales[r][j / group_size]
//
// All three must be contiguous and on the backend's device. group_size must be a positive multiple
// of 8.
Status dequantize_int4(Backend& backend, const TensorView& out, const TensorView& packed,
                       const TensorView& scales, int group_size);

// ggml block-quantized weights, as a GGUF file stores them, to F32:
//
//   blocks  U8 [rows, row_bytes]  each row is cols / ggml_block_size(type) blocks of `type`
//   out     F32 [rows, cols]
//
// Both must be contiguous and on the backend's device. The host results equal ggml's CPU
// dequantization bit for bit. CUDA computes what llama.cpp's CUDA kernels compute, which is the
// same except for Q4_K and Q5_K: there d * q - m is one fused multiply-add, rounded once, where
// the host rounds the product first.
Status dequantize_ggml(Backend& backend, const TensorView& out, const TensorView& blocks,
                       GgmlType type);

// Whether dequantize_ggml handles `type`: the block formats in the Qwen4 GGUF checkpoint, Q8_0,
// Q4_K, Q5_K, Q6_K, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS.
bool dequantize_ggml_supports(GgmlType type);

} // namespace cookillm
