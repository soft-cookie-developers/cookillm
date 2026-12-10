#pragma once

// CUDA implementation of dequantize_ggml. Arguments are already checked by kernels/dequant.cpp.

#include "core/cuda_backend.hpp"
#include "core/ggml_type.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

// Queues the kernel on backend.stream() and reports launch errors.
Status dequantize_ggml(CudaBackend& backend, const TensorView& out, const TensorView& blocks,
                       GgmlType type);

} // namespace cookillm::cuda
