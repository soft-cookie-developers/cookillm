#pragma once

// CUDA implementation of kernels/f32_matmul.hpp, through cuBLAS as llama.cpp's
// ggml_cuda_mul_mat_cublas calls it. Arguments are already checked by kernels/f32_matmul.cpp.

#include "core/cuda_backend.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::cuda {

std::int64_t f32_matmul_workspace_bytes(DType dtype, std::int64_t n, std::int64_t cols);

Status f32_matmul(CudaBackend& backend, const TensorView& out, const TensorView& in,
                  const TensorView& weight, const TensorView& workspace);

} // namespace cookillm::cuda
