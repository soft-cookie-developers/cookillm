#include "core/cublas_handle.hpp"

#include <string>

namespace cookillm {

Result<CublasHandle> CublasHandle::create(cudaStream_t stream) {
  cublasHandle_t handle = nullptr;
  COOKILLM_CUBLAS_RETURN_IF_ERROR(cublasCreate(&handle));
  CublasHandle owner(handle);
  COOKILLM_CUBLAS_RETURN_IF_ERROR(cublasSetStream(handle, stream));
  COOKILLM_CUBLAS_RETURN_IF_ERROR(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
  return owner;
}

Status cublas_status(cublasStatus_t status, const char* expression, const char* file, int line) {
  if (status == CUBLAS_STATUS_SUCCESS) {
    return Status::ok();
  }
  return Status(StatusCode::kCudaError,
                std::string(expression) + " failed with " + cublasGetStatusName(status) + " (" +
                    cublasGetStatusString(status) + ") at " + file + ":" + std::to_string(line));
}

} // namespace cookillm
