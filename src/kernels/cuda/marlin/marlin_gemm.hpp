#pragma once

// Launching Marlin for bf16 activations and uint4b8 weights with groups of 128. Adapted from
// vLLM; see marlin_gemm.cu.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"

#include <cstddef>

namespace cookillm::cuda::marlin_detail {

// Bytes of device scratch marlin_gemm needs for `m` rows: the per-SM lock counters, then the fp32
// partial sums of the global reduction.
std::size_t gemm_workspace_bytes(const CudaBackend& backend, int m);

struct GemmArgs {
  const void* a = nullptr;      // bf16 [m, k], row stride k
  const void* b = nullptr;      // Marlin-repacked weights, [k / 16, n * 2] 32-bit words
  const void* scales = nullptr; // bf16 [k / 128, n] in Marlin's scale order
  void* c = nullptr;            // bf16 [m, n]
  void* workspace = nullptr;    // gemm_workspace_bytes(m) bytes, 16-byte aligned
  int m = 0;
  int n = 0;
  int k = 0;
};

// Queues c = a * dequant(b)^T on the backend's stream. n must be a multiple of 64 and k of 128.
// Fails with kInvalidArgument when no built kernel variant fits the shape.
Status marlin_gemm(const CudaBackend& backend, const GemmArgs& args);

} // namespace cookillm::cuda::marlin_detail
