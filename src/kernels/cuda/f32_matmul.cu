// The cuBLAS calls of llama.cpp's ggml_cuda_mul_mat_cublas_impl (ggml/src/ggml-cuda/ggml-cuda.cu)
// for one matrix on compute capability 8.6, where ggml_cuda_mul_mat_cublas picks BF16 compute
// for BF16 weights and F32 compute for F32 weights:
//
// - BF16: the activations are converted to bfloat16 as convert.cu's convert_unary converts them
//   (round to nearest even), then cublasGemmEx multiplies bfloat16 by bfloat16 into float32 with
//   float32 sums (ggml's prefer_f32_output holds on NVIDIA).
// - F32: cublasSgemm, which the handle's CUBLAS_TF32_TENSOR_OP_MATH lets run on TF32 tensor cores.
//
// Both use the weights transposed (CUBLAS_OP_T) against the activations, giving out with the
// rows of the weights fastest, and the leading dimension of out is its row stride.

#include "core/cuda_check.hpp"
#include "kernels/cuda/f32_matmul.hpp"
#include "kernels/cuda/launch.hpp"

#include <cstdint>
#include <cublas_v2.h>

#include <cuda_bf16.h>

namespace cookillm::cuda {
namespace {

constexpr int kThreads = 256; // CUDA_DEQUANTIZE_BLOCK_SIZE in llama.cpp's convert.cu

__global__ void to_bf16_kernel(__nv_bfloat16* out, const float* in, std::int64_t count) {
  const std::int64_t i = static_cast<std::int64_t>(blockDim.x) * blockIdx.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  out[i] = __float2bfloat16(in[i]);
}

} // namespace

std::int64_t f32_matmul_workspace_bytes(DType dtype, std::int64_t n, std::int64_t cols) {
  return dtype == DType::kBF16 ? n * cols * static_cast<std::int64_t>(sizeof(__nv_bfloat16)) : 0;
}

Status f32_matmul(CudaBackend& backend, const TensorView& out, const TensorView& in,
                  const TensorView& weight, const TensorView& workspace) {
  const std::int64_t n = in.shape()[0];
  const std::int64_t rows = weight.shape()[0];
  const std::int64_t cols = weight.shape()[1];
  const std::int64_t ldc = out.strides()[0];
  const float alpha = 1.0f;
  const float beta = 0.0f;
  if (weight.dtype() == DType::kF32) {
    COOKILLM_CUBLAS_RETURN_IF_ERROR(cublasSgemm(
        backend.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows), static_cast<int>(n),
        static_cast<int>(cols), &alpha, static_cast<const float*>(weight.data()),
        static_cast<int>(cols), static_cast<const float*>(in.data()), static_cast<int>(cols), &beta,
        static_cast<float*>(out.data()), static_cast<int>(ldc)));
    return Status::ok();
  }
  const std::int64_t count = n * cols;
  auto* in_bf16 = static_cast<__nv_bfloat16*>(workspace.data());
  to_bf16_kernel<<<static_cast<unsigned>((count + kThreads - 1) / kThreads), kThreads, 0,
                   backend.stream()>>>(in_bf16, static_cast<const float*>(in.data()), count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  COOKILLM_CUBLAS_RETURN_IF_ERROR(cublasGemmEx(
      backend.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows), static_cast<int>(n),
      static_cast<int>(cols), &alpha, weight.data(), CUDA_R_16BF, static_cast<int>(cols), in_bf16,
      CUDA_R_16BF, static_cast<int>(cols), &beta, out.data(), CUDA_R_32F, static_cast<int>(ldc),
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  return Status::ok();
}

} // namespace cookillm::cuda
