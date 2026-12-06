#pragma once

// CUDA implementations of silu_mul, sigmoid_gate_mul and add. Arguments are already checked by
// kernels/elementwise.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

Status silu_mul(CudaBackend& backend, const TensorView& out, const TensorView& gate,
                const TensorView& up);

Status sigmoid_gate_mul(CudaBackend& backend, const TensorView& out, const TensorView& x,
                        const TensorView& gate);

Status add(CudaBackend& backend, const TensorView& out, const TensorView& a, const TensorView& b);

} // namespace cookillm::cuda
