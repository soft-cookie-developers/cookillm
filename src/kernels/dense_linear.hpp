#pragma once

// A linear layer with plain BF16 weights, for the small projections the checkpoint keeps
// unquantized (the Gated DeltaNet a and b projections).

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm {

// out = bf16(in @ weight^T), summed in float32 and rounded once.
//
//   out     BF16 [rows, out_features], contiguous
//   in      BF16 [rows, in_features], contiguous
//   weight  BF16 [out_features, in_features], contiguous
Status bf16_linear(Backend& backend, const TensorView& out, const TensorView& in,
                   const TensorView& weight);

} // namespace cookillm
