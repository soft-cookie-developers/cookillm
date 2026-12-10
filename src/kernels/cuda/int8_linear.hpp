#pragma once

// CUDA implementation of int8_linear. Arguments are already checked by kernels/int8_linear.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "kernels/int8_linear.hpp"

namespace cookillm::cuda {

Status int8_linear(CudaBackend& backend, const TensorView& out, const TensorView& in,
                   const Int8Linear& weights);

} // namespace cookillm::cuda
