#pragma once

// The gated delta rule of gated_delta_step_f32 over a run of one sequence's tokens at once, by
// llama.cpp's chunked tensor-core kernel (ggml_cuda_gdn_mma_launch, vendored unmodified in
// third_party/ggml). The kernel advances 16 tokens at a time: within a chunk the recurrence becomes
// matrix products and one small triangular solve, and the state is updated once per chunk.
//
// Its inputs are made as llama.cpp's qwen4exp graph makes them, with the same arithmetic:
//
//   q, k  = rms_norm(x, eps / dk) / sqrt(dk) per key head    (build_gdn_l2_norm)
//   beta  = sigmoid(beta_alpha[t, h])
//   g     = softplus(beta_alpha[t, value_heads + h] + dt_bias[h]) * a[h], linear above 20
//
// and the kernel works on a copy of the sequence's state, which is then written back, as
// llama.cpp's graph copies the state in and out of its cache. The result is that of the token by
// token rule up to rounding: the chunks sum in another order, and the kernel multiplies with each
// float operand split into two bfloat16 halves.
//
// Only the CUDA devices llama.cpp has tuned it for run it (compute capability 8.6, 8.9, 12.0 and
// 12.1), for the head layouts it takes: 16 key heads, 16, 32, 48 or 64 value heads, and heads of
// kGatedDeltaChunkedDim values.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm {

// The head size the kernel is built for, and the fewest tokens it takes (fewer run token by token
// in llama.cpp too).
inline constexpr std::int64_t kGatedDeltaChunkedDim = 128;
inline constexpr std::int64_t kGatedDeltaChunkedMinTokens = 64;

// True when `backend` runs the kernel for heads of `dim` values, `key_heads` of q and k and
// `value_heads` of v. The first call for a device also sets up the kernel on it, so make it
// before recording.
bool gated_delta_chunked_supported(Backend& backend, std::int64_t key_heads,
                                   std::int64_t value_heads, std::int64_t dim);

// Bytes of workspace gated_delta_chunked_f32 takes for `n` tokens.
std::int64_t gated_delta_chunked_workspace_bytes(std::int64_t n, std::int64_t key_heads,
                                                 std::int64_t value_heads, std::int64_t dim);

// The rule over rows 0 to n - 1, which are one sequence's consecutive tokens, in slots[0]'s state.
// Shapes as gated_delta_step_f32, with n at least kGatedDeltaChunkedMinTokens and dim
// kGatedDeltaChunkedDim; conv's rows may be spaced apart. Only slots[0] is read. A slot outside the
// state gives NaN rows and leaves every state as it was.
//
//   workspace  U8 [gated_delta_chunked_workspace_bytes(n, ...)], on the device
Status gated_delta_chunked_f32(Backend& backend, const TensorView& out, const TensorView& conv,
                               const TensorView& beta_alpha, const TensorView& dt_bias,
                               const TensorView& a, const TensorView& state,
                               const TensorView& slots, std::int64_t key_heads, float eps,
                               const TensorView& workspace);

} // namespace cookillm
