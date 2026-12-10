#pragma once

// CUDA implementations of the float32 Gated DeltaNet steps. Arguments are already checked by
// kernels/gated_delta_f32.cpp. A slot outside the state gives a NaN row and leaves every state
// as it was.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::cuda {

Status conv1d_silu_f32(CudaBackend& backend, const TensorView& out, const TensorView& in,
                       const TensorView& state, const TensorView& weight, const TensorView& slots,
                       const TensorView& history);

Status gated_delta_step_f32(CudaBackend& backend, const TensorView& out, const TensorView& conv,
                            const TensorView& beta_alpha, const TensorView& dt_bias,
                            const TensorView& a, const TensorView& state, const TensorView& slots,
                            std::int64_t key_heads, float eps, const TensorView& history);

} // namespace cookillm::cuda
