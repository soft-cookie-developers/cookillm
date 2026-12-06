#include "core/cuda_backend.hpp"

#include "core/cuda_check.hpp"

#include <utility>

namespace cookillm {

Result<CudaBackend> CudaBackend::create() {
  CudaDeviceProperties properties;
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetDevice(&properties.device));
  int major = 0;
  int minor = 0;
  COOKILLM_CUDA_RETURN_IF_ERROR(
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, properties.device));
  COOKILLM_CUDA_RETURN_IF_ERROR(
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, properties.device));
  properties.compute_capability = major * 10 + minor;
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaDeviceGetAttribute(
      &properties.multiprocessor_count, cudaDevAttrMultiProcessorCount, properties.device));
  COOKILLM_CUDA_RETURN_IF_ERROR(
      cudaDeviceGetAttribute(&properties.max_shared_memory_per_block_optin,
                             cudaDevAttrMaxSharedMemoryPerBlockOptin, properties.device));

  Stream stream;
  COOKILLM_ASSIGN_OR_RETURN(stream, Stream::create());
  return CudaBackend(std::move(stream), properties);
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

Status CudaBackend::fill_zero(void* dst, std::size_t bytes) {
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaMemsetAsync(dst, 0, bytes, stream_.get()));
  return Status::ok();
}

} // namespace cookillm
