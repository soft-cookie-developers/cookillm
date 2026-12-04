#include "core/stream.hpp"

#include "core/cuda_check.hpp"

#include <cstdio>
#include <utility>

namespace cookillm {

Result<Stream> Stream::create() {
  cudaStream_t stream = nullptr;
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  return Stream(stream);
}

Stream::Stream(Stream&& other) noexcept : stream_(std::exchange(other.stream_, nullptr)) {}

Stream& Stream::operator=(Stream&& other) noexcept {
  if (this != &other) {
    destroy();
    stream_ = std::exchange(other.stream_, nullptr);
  }
  return *this;
}

Stream::~Stream() {
  destroy();
}

Status Stream::synchronize() const {
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream_));
  return Status::ok();
}

void Stream::destroy() {
  if (stream_ == nullptr) {
    return;
  }
  // A destructor has no caller to return an error to, so a failure is reported on stderr.
  const Status status =
      cuda_status(cudaStreamDestroy(stream_), "cudaStreamDestroy", __FILE__, __LINE__);
  if (!status.is_ok()) {
    std::fprintf(stderr, "cookillm: %s\n", status.to_string().c_str());
  }
  stream_ = nullptr;
}

} // namespace cookillm
