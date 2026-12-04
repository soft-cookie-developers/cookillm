#pragma once

// An owning, move-only CUDA stream.

#include "core/status.hpp"

#include <cuda_runtime_api.h>

namespace cookillm {

class Stream {
public:
  Stream() = default;

  // A stream that does not synchronize with the legacy default stream.
  static Result<Stream> create();

  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  Stream(Stream&& other) noexcept;
  Stream& operator=(Stream&& other) noexcept;
  ~Stream();

  cudaStream_t get() const { return stream_; }

  // Blocks until all work queued on the stream has finished.
  Status synchronize() const;

private:
  explicit Stream(cudaStream_t stream) : stream_(stream) {}
  void destroy();

  cudaStream_t stream_ = nullptr;
};

} // namespace cookillm
