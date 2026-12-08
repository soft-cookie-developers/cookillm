#pragma once

// CUDA implementation of f32_linear. Arguments are already checked by kernels/f32_linear.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

Status f32_linear(CudaBackend& backend, const TensorView& out, const TensorView& in,
                  const TensorView& weight);

} // namespace cookillm::cuda
