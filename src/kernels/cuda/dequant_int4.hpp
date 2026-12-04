#pragma once

// CUDA implementation of dequantize_int4. Arguments are already checked by kernels/dequant.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

// Queues the kernel on backend.stream() and reports launch errors.
Status dequantize_int4(CudaBackend& backend, const TensorView& out, const TensorView& packed,
                       const TensorView& scales, int group_size);

} // namespace cookillm::cuda
