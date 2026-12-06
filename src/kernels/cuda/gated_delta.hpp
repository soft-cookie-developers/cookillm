#pragma once

// CUDA implementations of causal_conv1d_update and gated_delta_rule_decode. Arguments are already
// checked by kernels/gated_delta.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::cuda {

Status causal_conv1d_update(CudaBackend& backend, const TensorView& out, const TensorView& in,
                            const TensorView& state, const TensorView& weight,
                            const TensorView& slots);

Status gated_delta_rule_decode(CudaBackend& backend, const TensorView& out, const TensorView& qkv,
                               const TensorView& a, const TensorView& b, const TensorView& a_log,
                               const TensorView& dt_bias, const TensorView& state,
                               const TensorView& slots, std::int64_t key_heads, float scale);

} // namespace cookillm::cuda
