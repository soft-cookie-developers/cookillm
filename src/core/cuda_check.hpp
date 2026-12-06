#pragma once

// Turning CUDA runtime errors into Status.

#include "core/status.hpp"

#include <cuda_runtime_api.h>

namespace cookillm {

// Ok for cudaSuccess, otherwise a kCudaError Status naming the call, the CUDA error and where it
// happened. A failure is reported once: the runtime's record of it as the last error is cleared.
Status cuda_status(cudaError_t error, const char* expression, const char* file, int line);

} // namespace cookillm

// Evaluates a CUDA runtime call and returns its Status from the enclosing function on failure.
#define COOKILLM_CUDA_RETURN_IF_ERROR(expr)                                                        \
  COOKILLM_RETURN_IF_ERROR(::cookillm::cuda_status((expr), #expr, __FILE__, __LINE__))
