#pragma once

// CUDA implementations of rms_norm and rms_norm_gated. Arguments are already checked by
// kernels/norm.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

Status rms_norm(CudaBackend& backend, const TensorView& out, const TensorView& in,
                const TensorView& weight, float eps);

Status rms_norm_gated(CudaBackend& backend, const TensorView& out, const TensorView& in,
                      const TensorView& gate, const TensorView& weight, float eps);

} // namespace cookillm::cuda
