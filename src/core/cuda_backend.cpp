#include "core/cuda_backend.hpp"

#include "core/cuda_check.hpp"

#include <functional>
#include <memory>
#include <utility>

namespace cookillm {
namespace {

class CudaRecording final : public Recording {
public:
  explicit CudaRecording(cudaGraphExec_t exec) : exec_(exec) {}
  ~CudaRecording() override { cudaGraphExecDestroy(exec_); }
  CudaRecording(const CudaRecording&) = delete;
  CudaRecording& operator=(const CudaRecording&) = delete;

  cudaGraphExec_t exec() const { return exec_; }

private:
  cudaGraphExec_t exec_;
};

// Owns a captured graph until it is instantiated.
class GraphOwner {
public:
  ~GraphOwner() {
    if (graph != nullptr) {
      cudaGraphDestroy(graph);
    }
  }
  cudaGraph_t graph = nullptr;
};

} // namespace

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
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaDeviceGetAttribute(&properties.max_blocks_per_multiprocessor,
                                                       cudaDevAttrMaxBlocksPerMultiprocessor,
                                                       properties.device));

  Stream stream;
  COOKILLM_ASSIGN_OR_RETURN(stream, Stream::create());
  Result<CublasHandle> cublas = CublasHandle::create(stream.get());
  COOKILLM_RETURN_IF_ERROR(cublas.status());
  return CudaBackend(std::move(stream), std::move(cublas).value(), properties);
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

Status CudaBackend::copy_on_device(void* dst, const void* src, std::size_t bytes) {
  COOKILLM_CUDA_RETURN_IF_ERROR(
      cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream_.get()));
  return Status::ok();
}

Status CudaBackend::fill_zero(void* dst, std::size_t bytes) {
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaMemsetAsync(dst, 0, bytes, stream_.get()));
  return Status::ok();
}

Result<std::optional<std::size_t>> CudaBackend::free_memory() {
  std::size_t free = 0;
  std::size_t total = 0;
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaMemGetInfo(&free, &total));
  return std::optional<std::size_t>(free);
}

Result<std::unique_ptr<Recording>> CudaBackend::record(const std::function<Status()>& enqueue) {
  COOKILLM_CUDA_RETURN_IF_ERROR(
      cudaStreamBeginCapture(stream_.get(), cudaStreamCaptureModeThreadLocal));
  const Status queued = enqueue();
  // Capture ends whether or not the work was queued, so the stream is usable afterwards.
  GraphOwner owner;
  const cudaError_t ended = cudaStreamEndCapture(stream_.get(), &owner.graph);
  COOKILLM_RETURN_IF_ERROR(queued);
  COOKILLM_CUDA_RETURN_IF_ERROR(ended);
  cudaGraphExec_t exec = nullptr;
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGraphInstantiate(&exec, owner.graph, 0));
  return std::unique_ptr<Recording>(std::make_unique<CudaRecording>(exec));
}

Status CudaBackend::replay(const Recording& recording) {
  const auto* cuda = dynamic_cast<const CudaRecording*>(&recording);
  if (cuda == nullptr) {
    return Status(StatusCode::kInvalidArgument, "the recording is not from a CUDA backend");
  }
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGraphLaunch(cuda->exec(), stream_.get()));
  return Status::ok();
}

} // namespace cookillm
