#pragma once

// A cuBLAS handle bound to one stream, set up as llama.cpp's CUDA backend sets up its own, so that
// cuBLAS picks the same algorithms and the products round as llama.cpp's do.

#include "core/status.hpp"

#include <cublas_v2.h>
#include <memory>

#include <cuda_runtime_api.h>

namespace cookillm {

class CublasHandle {
public:
  // A handle for the current device whose work is queued on `stream`, with TF32 tensor-core math
  // allowed for float32 products (CUBLAS_TF32_TENSOR_OP_MATH), as llama.cpp allows it.
  static Result<CublasHandle> create(cudaStream_t stream);

  cublasHandle_t get() const { return handle_.get(); }

private:
  struct Destroy {
    void operator()(cublasContext* handle) const { cublasDestroy(handle); }
  };
  explicit CublasHandle(cublasHandle_t handle) : handle_(handle) {}

  std::unique_ptr<cublasContext, Destroy> handle_;
};

// Ok for CUBLAS_STATUS_SUCCESS, otherwise a kCudaError Status naming the call, the cuBLAS status
// and where it happened.
Status cublas_status(cublasStatus_t status, const char* expression, const char* file, int line);

} // namespace cookillm

// Evaluates a cuBLAS call and returns its Status from the enclosing function on failure.
#define COOKILLM_CUBLAS_RETURN_IF_ERROR(expr)                                                      \
  COOKILLM_RETURN_IF_ERROR(::cookillm::cublas_status((expr), #expr, __FILE__, __LINE__))
