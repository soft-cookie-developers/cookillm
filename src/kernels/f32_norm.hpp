#pragma once

// RMSNorms on float32 activations, as ggml_rms_norm followed by a weight multiply computes them:
// x / sqrt(mean(x^2) + eps) * w, all in float32. GGUF checkpoints store the weight as the factor
// itself (any 1 + w offset is folded in by the converter).

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm {

// out[t][g] = rms_norm(in[t][g]) * weight[g % weight groups], one norm per row of `dim` values.
//
//   in      F32 [n, groups, dim]; the dim values of a row are adjacent, rows and tokens may be
//           spaced apart (one head of a wider projection, for example)
//   weight  F32 [weight_groups, dim], weight_groups 1 (shared) or `groups` (one per row)
//   out     F32 [n, groups, dim], contiguous; may be the same memory as a contiguous `in`
//   q8      U8 [n, groups * dim / 32 * 36], or an empty view: when given, out is also written
//           there as quantize_q8_1 of out viewed as [n, groups * dim] writes it
Status rms_norm_f32(Backend& backend, const TensorView& out, const TensorView& in,
                    const TensorView& weight, float eps, const TensorView& q8 = TensorView());

// out = rms_norm(in) * weight * sigmoid(gate), per row of `dim` values: the Gated DeltaNet output
// norm of Qwen4 (sigmoid output gate).
//
//   in      F32 [n, groups, dim], contiguous
//   gate    F32 [n, groups, dim]; rows may be spaced apart like rms_norm_f32's `in`
//   weight  F32 [dim]
//   out     F32 [n, groups, dim], contiguous; may be the same memory as in
Status rms_norm_sigmoid_gated_f32(Backend& backend, const TensorView& out, const TensorView& in,
                                  const TensorView& gate, const TensorView& weight, float eps);

} // namespace cookillm
