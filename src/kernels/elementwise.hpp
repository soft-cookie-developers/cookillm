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

// out = bf16(x * bf16(sigmoid(gate))), the attention output gate as the model code computes it:
// torch.sigmoid on the bf16 gate rounds to bf16, and the product of two bf16 tensors rounds again.
// out and x are contiguous BF16 [rows, cols]; gate's rows may be spaced apart, as the gate half of
// each head in q_proj's output is. out may be the same memory as x.
Status sigmoid_gate_mul(Backend& backend, const TensorView& out, const TensorView& x,
                        const TensorView& gate);

// out = bf16(a + b) for contiguous BF16 tensors of one shape; out may be the same memory as a or b.
Status add(Backend& backend, const TensorView& out, const TensorView& a, const TensorView& b);

} // namespace cookillm
