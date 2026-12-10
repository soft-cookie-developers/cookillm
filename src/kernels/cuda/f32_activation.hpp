#pragma once

// CUDA implementations of the float32 activations. Arguments are already checked by
// kernels/f32_activation.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

Status swiglu_f32(CudaBackend& backend, const TensorView& out, const TensorView& gate,
                  const TensorView& up);

Status sigmoid_mul_f32(CudaBackend& backend, const TensorView& out, const TensorView& x,
                       const TensorView& gate);

} // namespace cookillm::cuda
