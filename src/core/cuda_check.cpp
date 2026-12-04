#include "core/cuda_check.hpp"

#include <string>

namespace cookillm {

Status cuda_status(cudaError_t error, const char* expression, const char* file, int line) {
  if (error == cudaSuccess) {
    return Status::ok();
  }
  return Status(StatusCode::kCudaError,
                std::string(expression) + " failed with " + cudaGetErrorName(error) + " (" +
                    cudaGetErrorString(error) + ") at " + file + ":" + std::to_string(line));
}

} // namespace cookillm
