#pragma once

// CUDA implementation of gated_delta_chunked_f32. Arguments are already checked by
// kernels/gated_delta_chunked.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::cuda {

bool gated_delta_chunked_supported(std::int64_t key_heads, std::int64_t value_heads,
                                   std::int64_t dim);

std::int64_t gated_delta_chunked_workspace_bytes(std::int64_t n, std::int64_t key_heads,
                                                 std::int64_t value_heads, std::int64_t dim);

Status gated_delta_chunked_f32(CudaBackend& backend, const TensorView& out, const TensorView& conv,
                               const TensorView& beta_alpha, const TensorView& dt_bias,
                               const TensorView& a, const TensorView& state,
                               const TensorView& slots, std::int64_t key_heads, float eps,
                               const TensorView& workspace);

} // namespace cookillm::cuda
