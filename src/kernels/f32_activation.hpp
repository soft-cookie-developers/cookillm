#pragma once

// Elementwise activations on float32 tensors, as ggml computes them.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm {

// out = silu(gate) * up, silu(z) = z / (1 + exp(-z)): the gated feed-forward activation. All three
// are contiguous F32 tensors of one shape; out may be the same memory as gate or up.
Status swiglu_f32(Backend& backend, const TensorView& out, const TensorView& gate,
                  const TensorView& up);

// out = x * sigmoid(gate): the attention output gate.
//
//   x     F32 [n, groups, dim], contiguous
//   gate  F32 [n, groups, dim]; the values of a row adjacent, rows and tokens may be spaced apart
//   out   F32 [n, groups, dim], contiguous; may be the same memory as x
Status sigmoid_mul_f32(Backend& backend, const TensorView& out, const TensorView& x,
                       const TensorView& gate);

} // namespace cookillm
