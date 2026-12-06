#include "core/cuda_check.hpp"

#include <string>

namespace cookillm {

Status cuda_status(cudaError_t error, const char* expression, const char* file, int line) {
  if (error == cudaSuccess) {
    return Status::ok();
  }
  // The runtime also records the error as the thread's last error, which the next
  // cudaGetLastError() would report again, for example after a kernel launch that itself
  // succeeded. This Status is the one report, so clear the record. Sticky errors (a faulted
  // context) are not cleared by this and keep failing later calls, as they should.
  static_cast<void>(cudaGetLastError());
  return Status(StatusCode::kCudaError,
                std::string(expression) + " failed with " + cudaGetErrorName(error) + " (" +
                    cudaGetErrorString(error) + ") at " + file + ":" + std::to_string(line));
}

} // namespace cookillm
