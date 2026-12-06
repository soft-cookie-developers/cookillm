#pragma once

// CUDA implementation of bf16_linear. Arguments are already checked by kernels/dense_linear.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

Status bf16_linear(CudaBackend& backend, const TensorView& out, const TensorView& in,
                   const TensorView& weight);

} // namespace cookillm::cuda
