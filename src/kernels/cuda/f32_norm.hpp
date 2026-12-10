#pragma once

// CUDA implementations of the float32 RMSNorms. Arguments are already checked by
// kernels/f32_norm.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

Status rms_norm_f32(CudaBackend& backend, const TensorView& out, const TensorView& in,
                    const TensorView& weight, float eps, const TensorView& q8);

Status rms_norm_sigmoid_gated_f32(CudaBackend& backend, const TensorView& out, const TensorView& in,
                                  const TensorView& gate, const TensorView& weight, float eps);

} // namespace cookillm::cuda
