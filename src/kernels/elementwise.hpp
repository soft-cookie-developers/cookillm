#pragma once

// Elementwise operations between activations: the gated SiLU of the MLP and the residual add.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm {

// out = bf16(silu(gate) * up), computed in float32 with silu(z) = z / (1 + exp(-z)), as vLLM's
// SiluAndMul. All three are contiguous BF16 [rows, cols]; out may be the same memory as gate or up.
Status silu_mul(Backend& backend, const TensorView& out, const TensorView& gate,
                const TensorView& up);

// out = bf16(a + b) for contiguous BF16 tensors of one shape; out may be the same memory as a or b.
Status add(Backend& backend, const TensorView& out, const TensorView& a, const TensorView& b);

} // namespace cookillm
