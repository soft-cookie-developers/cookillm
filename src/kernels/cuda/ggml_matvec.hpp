#pragma once

// CUDA implementation of quantize_q8_1, ggml_matvec and ggml_matvec_experts. Arguments are already
// checked by kernels/ggml_matvec.cpp.

#include "core/cuda_backend.hpp"
#include "core/ggml_type.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm::cuda {

Status quantize_q8_1(CudaBackend& backend, const TensorView& out, const TensorView& in);

Status ggml_matvec(CudaBackend& backend, const TensorView& out, const TensorView& weights,
                   GgmlType type, const TensorView& in);

Status ggml_matvec_experts(CudaBackend& backend, const TensorView& out, const TensorView& weights,
                           GgmlType type, const TensorView& in, const TensorView& ids);

} // namespace cookillm::cuda
