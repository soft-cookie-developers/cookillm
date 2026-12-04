#include "core/cuda_backend.hpp"

#include "core/cuda_check.hpp"

#include <utility>

namespace cookillm {

Result<CudaBackend> CudaBackend::create() {
  Stream stream;
  COOKILLM_ASSIGN_OR_RETURN(stream, Stream::create());
  return CudaBackend(std::move(stream));
}

Status CudaBackend::copy_to_device(void* dst, const void* src, std::size_t bytes) {
  COOKILLM_CUDA_RETURN_IF_ERROR(
      cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_.get()));
  return Status::ok();
}

Status CudaBackend::copy_to_host(void* dst, const void* src, std::size_t bytes) {
  COOKILLM_CUDA_RETURN_IF_ERROR(
      cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream_.get()));
  return Status::ok();
}

} // namespace cookillm
