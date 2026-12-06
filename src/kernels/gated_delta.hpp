#pragma once

// The two stateful steps of a Gated DeltaNet layer in decode, one new token per sequence, with
// the rounding of vLLM's fused kernels: each computes in float32 and rounds its output once.
// Each sequence owns a state slot; a negative slot marks a padding row, whose output is zero and
// whose state nothing touches. Two rows of one step must not share a slot.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm {

inline constexpr std::int64_t kMaxConvWidth = 8;
inline constexpr std::int64_t kMaxDeltaKeyDim = 256;

// The short causal convolution with silu, as causal_conv1d_update:
//
//   out[t, c] = bf16(silu(sum_j weight[c, j] * window[j])), window = state[slot, c, :] then in[t,
//   c]
//
// summed oldest first in float32. The state then drops its oldest input and keeps in[t, c].
//
//   out     BF16 [tokens, channels], contiguous
//   in      BF16 [tokens, channels], rows may be spaced apart
//   state   BF16 [slots, channels, width - 1], the newest input last
//   weight  BF16 [channels, width], width at most kMaxConvWidth
//   slots   I32 [tokens]
//
// A slot at or beyond the state's count is an error on the host; on CUDA it gives a NaN row.
Status causal_conv1d_update(Backend& backend, const TensorView& out, const TensorView& in,
                            const TensorView& state, const TensorView& weight,
                            const TensorView& slots);

// One step of the gated delta rule, as vLLM's fused recurrent decode kernel. Per value head h,
// reading key head h / (value_heads / key_heads):
//
//   q, k   = l2 normalized in float32 (x / sqrt(|x|^2 + 1e-6)), q then times `scale`
//   g      = -exp(a_log[h]) * softplus(a[t, h] + dt_bias[h]), softplus linear above 20
//   beta   = bf16(sigmoid(b[t, h]))
//   S      = S * exp(g); u = (v - S k) * beta; S = S + u k^T
//   out    = bf16(S q)
//
//   out      BF16 [tokens, value_heads, value_dim], contiguous
//   qkv      BF16 [tokens, 2 * key_heads * key_dim + value_heads * value_dim], q then k then v;
//            rows may be spaced apart
//   a, b     BF16 [tokens, value_heads], contiguous
//   a_log    BF16 [value_heads]
//   dt_bias  BF16 [value_heads]
//   state    F32 [slots, value_heads, value_dim, key_dim]
//   slots    I32 [tokens]
//
// key_dim is at most kMaxDeltaKeyDim. A slot at or beyond the state's count is an error on the
// host; on CUDA it gives a NaN row.
Status gated_delta_rule_decode(Backend& backend, const TensorView& out, const TensorView& qkv,
                               const TensorView& a, const TensorView& b, const TensorView& a_log,
                               const TensorView& dt_bias, const TensorView& state,
                               const TensorView& slots, float scale);

} // namespace cookillm
