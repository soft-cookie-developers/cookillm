#pragma once

// A compute backend: the device it runs on, where its memory comes from, and how to wait for the
// work queued on it. This header is the only part of the kernel layer every backend shares.
//
// Kernels are declared once, without naming a backend, as free functions that take the backend
// first:
//
//   Status rms_norm(Backend& backend, const TensorView& out, const TensorView& in,
//                   const TensorView& weight, float eps);
//
// Such a function checks its arguments on the host (dtypes, shapes, and require_device for every
// tensor), then calls the implementation for backend.device(). Implementations live in one
// directory per backend and reach their own API through the concrete class, for example
// CudaBackend::stream(). Work is queued in order and runs asynchronously; read results on the
// host only after synchronize().

#include "core/allocator.hpp"
#include "core/device.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>

namespace cookillm {

// Work a backend recorded once, to queue again as a unit with Backend::replay(). It reads and
// writes the same memory each time it runs: what changes between runs must be copied into that
// memory first.
class Recording {
public:
  virtual ~Recording() = default;
};

class Backend {
public:
  virtual ~Backend() = default;

  Backend(const Backend&) = delete;
  Backend& operator=(const Backend&) = delete;

  // The memory space this backend's kernels read and write.
  virtual Device device() const = 0;

  // Memory for tensors this backend's kernels use. Allocations are on device().
  virtual Allocator& allocator() = 0;

  // Blocks until all work queued so far has finished, and reports the first error it raised.
  virtual Status synchronize() = 0;

  // Queues a copy of `bytes` from host memory at `src` to this backend's memory at `dst`. `src`
  // must stay valid and unchanged until synchronize() returns.
  virtual Status copy_to_device(void* dst, const void* src, std::size_t bytes) = 0;

  // Queues a copy of `bytes` from this backend's memory at `src` to host memory at `dst`. Read
  // `dst` only after synchronize() returns.
  virtual Status copy_to_host(void* dst, const void* src, std::size_t bytes) = 0;

  // Queues setting `bytes` of this backend's memory at `dst` to zero.
  virtual Status fill_zero(void* dst, std::size_t bytes) = 0;

  // Queues a copy of `bytes` from this backend's memory at `src` to its memory at `dst`; the two
  // must not overlap.
  virtual Status copy_on_device(void* dst, const void* src, std::size_t bytes) = 0;

  // Bytes of this backend's memory still free, as the device reports them, or nullopt where the
  // backend has no such bound of its own (host memory).
  virtual Result<std::optional<std::size_t>> free_memory() { return std::optional<std::size_t>(); }

  // Whether record() is supported. Where it is not, queue the work directly instead.
  virtual bool can_record() const { return false; }

  // Records the kernels and copies `enqueue` queues, without running them. `enqueue` must queue
  // only work on this backend: no synchronize(), and no copies from host memory, whose contents
  // would be read when recorded rather than when replayed. kInvalidArgument when the backend
  // cannot record.
  virtual Result<std::unique_ptr<Recording>> record(const std::function<Status()>& enqueue);

  // Queues the recorded work again. `recording` must come from this backend.
  virtual Status replay(const Recording& recording);

protected:
  Backend() = default;
  Backend(Backend&&) = default;
  Backend& operator=(Backend&&) = default;
};

// Ok when `view` lives on the backend's device. Otherwise kInvalidArgument naming `what` and both
// devices.
Status require_device(const Backend& backend, const TensorView& view, std::string_view what);

} // namespace cookillm
