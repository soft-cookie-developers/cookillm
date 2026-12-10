#pragma once

// The two stateful steps of a Gated DeltaNet layer in decode, in float32, as ggml computes them
// (ggml_ssm_conv and ggml_gated_delta_net), each sequence owning a state slot. The rows of a step
// are taken in order: rows that share a slot are that sequence's consecutive tokens, and each sees
// the state the earlier ones left.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm {

// The short causal convolution with silu:
//
//   out[t, c] = silu(sum_j weight[c, j] * window[j]),  window = state[slot, c, :] then in[t, c]
//
// The state then drops its oldest input and keeps in[t, c].
//
//   in      F32 [n, channels]; the values of a row adjacent, rows may be spaced apart
//   state   F32 [slots, channels, width - 1], the newest input last
//   weight  F32 [channels, width]
//   slots   I32 [n], each below the state's slot count
//   out     F32 [n, channels], contiguous
//   history F32 [n, channels, width - 1] contiguous, or an empty view: when given, row t's slot
//           state just after row t is also written to history[t], so that a step whose later
//           rows are dropped (a rejected speculative draft) can take its state back to any row
Status conv1d_silu_f32(Backend& backend, const TensorView& out, const TensorView& in,
                       const TensorView& state, const TensorView& weight, const TensorView& slots,
                       const TensorView& history = TensorView());

// One step of the gated delta rule. The convolved row holds q (key_heads x dk), then k (key_heads
// x dk), then v (value_heads x dv); value head h reads key head h % key_heads, as ggml broadcasts.
// With S the state of head h stored as S[j][i] (value index j, key index i):
//
//   q, k   = x / sqrt(sum(x^2) + eps) per key head
//   beta   = sigmoid(beta_alpha[t, h]),  g = softplus(beta_alpha[t, value_heads + h] +
//            dt_bias[h]) * a[h],  softplus linear above 20
//   S      = S * exp(g);  d[j] = (v[j] - S[j] . k) * beta;  S[j] += d[j] * k
//   out[j] = (S[j] . q) / sqrt(dv)
//
//   conv        F32 [n, 2 * key_heads * dk + value_heads * dv], contiguous
//   beta_alpha  F32 [n, 2 * value_heads], contiguous
//   dt_bias, a  F32 [value_heads]
//   state       F32 [slots, value_heads, dv, dk]
//   slots       I32 [n]
//   out         F32 [n, value_heads, dv], contiguous
//   history     F32 [n, value_heads, dv, dk] contiguous, or an empty view: when given, row t's
//               slot state just after row t, as for conv1d_silu_f32
//
// dk equals dv and is at most kMaxDeltaHeadDim.
inline constexpr std::int64_t kMaxDeltaHeadDim = 256;
Status gated_delta_step_f32(Backend& backend, const TensorView& out, const TensorView& conv,
                            const TensorView& beta_alpha, const TensorView& dt_bias,
                            const TensorView& a, const TensorView& state, const TensorView& slots,
                            std::int64_t key_heads, float eps,
                            const TensorView& history = TensorView());

} // namespace cookillm
