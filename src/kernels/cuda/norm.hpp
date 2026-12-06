#pragma once

// CUDA implementations of rms_norm, add_rms_norm and rms_norm_gated. Arguments are already checked
// by kernels/norm.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

Status rms_norm(CudaBackend& backend, const TensorView& out, const TensorView& in,
                const TensorView& weight, float eps);

// Fails with kInvalidArgument when a row's float32 sums do not fit in shared memory.
Status add_rms_norm(CudaBackend& backend, const TensorView& out, const TensorView& residual,
                    const TensorView& in, const TensorView& weight, float eps);

Status rms_norm_gated(CudaBackend& backend, const TensorView& out, const TensorView& in,
                      const TensorView& gate, const TensorView& weight, float eps);

} // namespace cookillm::cuda
