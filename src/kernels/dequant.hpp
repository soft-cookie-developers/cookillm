#pragma once

// Dequantizing packed integer weights into F32, for checking quantized GEMMs against a plain
// matmul and for inspecting weights.

#include "core/backend.hpp"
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

} // namespace cookillm
