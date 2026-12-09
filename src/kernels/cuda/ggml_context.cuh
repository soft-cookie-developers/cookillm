#pragma once

// A ggml-cuda backend context for one call into llama.cpp's kernels (third_party/ggml), on
// cookiLLM's stream, with a pool that hands out the caller's workspace. Shared by the files that
// launch llama.cpp's kernels through its own entry points.
//
// Include after cookiLLM's headers: the ggml headers define macros of their own.

#include "common.cuh"
#include "core/cuda_backend.hpp"
#include "core/tensor_view.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace cookillm::cuda::ggml_call {

inline constexpr std::int64_t kAlign = 256;

inline std::int64_t aligned(std::int64_t bytes) {
  return (bytes + kAlign - 1) / kAlign * kAlign;
}

// The memory ggml-cuda allocates from its pool during one call, handed out from the caller's
// workspace in order. Nothing is reused within a call; the workspace is free again once the work
// queued on the stream has read it, as for any of cookiLLM's scratch memory.
class WorkspacePool final : public ggml_cuda_pool {
public:
  WorkspacePool(void* data, std::size_t bytes) : data_(static_cast<char*>(data)), bytes_(bytes) {}

  void* alloc(std::size_t size, std::size_t* actual_size) override {
    const std::size_t at = static_cast<std::size_t>(aligned(static_cast<std::int64_t>(used_)));
    if (at + size > bytes_) {
      // Each caller's workspace function bounds every allocation, so this is a bug in one of them.
      GGML_ABORT("ggml_call: a workspace of %zu bytes is too small for %zu more", bytes_, size);
    }
    used_ = at + size;
    *actual_size = size;
    return data_ + at;
  }

  void free(void* ptr, std::size_t size) override {
    (void)ptr;
    (void)size;
  }

private:
  char* data_;
  std::size_t bytes_;
  std::size_t used_ = 0;
};

// A ggml-cuda context for one call on `backend`'s stream with `workspace` as its pool. The
// context's destructor (the shim's) leaves the stream alone.
struct Context {
  Context(CudaBackend& backend, const TensorView& workspace) : ggml(ggml_cuda_get_device()) {
    ggml.streams[ggml.device][0] = backend.stream();
    ggml.pools[ggml.device][0] = std::make_unique<WorkspacePool>(
        workspace.data(), static_cast<std::size_t>(workspace.numel()));
  }

  ggml_backend_cuda_context ggml;
};

} // namespace cookillm::cuda::ggml_call
