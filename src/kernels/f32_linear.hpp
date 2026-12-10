#pragma once

// Products of plain (not block-quantized) weights with float32 activations, as ggml computes them
// for the BF16 and F32 tensors of a GGUF checkpoint: every weight is widened to float32 and the
// sums run in float32.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm {

// out = in times the weights transposed.
//
//   weight  BF16 or F32 [rows, cols], contiguous
//   in      F32 [n, cols], contiguous
//   out     F32 [n, rows], contiguous
//
// n is at most kF32LinearMaxCols: the decode path multiplies a handful of tokens at a time.
inline constexpr std::int64_t kF32LinearMaxCols = 8;
Status f32_linear(Backend& backend, const TensorView& out, const TensorView& in,
                  const TensorView& weight);

} // namespace cookillm
