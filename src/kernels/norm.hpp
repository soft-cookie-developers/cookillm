#pragma once

// The RMSNorms of Qwen3.5, with the rounding vLLM uses.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm {

// out = bf16(x / rms(x) * (1 + weight)) per row, in float32, where rms(x) = sqrt(mean(x^2) + eps).
// The weight is stored as an offset from 1, as Qwen3_5RMSNorm and vLLM's GemmaRMSNorm apply it.
//
//   out     BF16 [rows, dim], contiguous
//   in      BF16 [rows, dim], rows may be spaced apart, for example one head of a projection
//   weight  BF16 [dim]
Status rms_norm(Backend& backend, const TensorView& out, const TensorView& in,
                const TensorView& weight, float eps);

// The residual add fused into the next RMSNorm, as vLLM's fused_add_rms_norm computes it:
//
//   sum      = in + residual, in float32
//   residual = bf16(sum)
//   out      = bf16(sum / rms(sum) * (1 + weight)), from the float32 sum, not the rounded one
//
//   out       BF16 [rows, dim], contiguous; may be the same memory as in
//   residual  BF16 [rows, dim], contiguous; read, then overwritten with the rounded sum
//   in        BF16 [rows, dim], rows may be spaced apart
//   weight    BF16 [dim], applied as 1 + w
//
// A zero residual makes this rms_norm(in) with residual = in, which is how vLLM starts the first
// layer, so a model can run every layer through this one kernel.
Status add_rms_norm(Backend& backend, const TensorView& out, const TensorView& residual,
                    const TensorView& in, const TensorView& weight, float eps);

// The Gated DeltaNet output norm, norm before gate, as vLLM's fused RMSNormGated computes it:
//
//   out = bf16(x / rms(x) * weight * silu(gate)), all in float32 and rounded once
//
// The weight multiplies directly, not as 1 + weight. `in` and `gate` may have spaced rows.
Status rms_norm_gated(Backend& backend, const TensorView& out, const TensorView& in,
                      const TensorView& gate, const TensorView& weight, float eps);

} // namespace cookillm
