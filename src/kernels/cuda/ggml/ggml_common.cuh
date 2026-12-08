#pragma once

// ggml's block layouts and lookup tables for device code, from the unmodified
// third_party/ggml/include/ggml/ggml-common.h (llama.cpp, MIT License, see
// third_party/ggml/LICENSE). The tables are __device__ arrays with internal linkage, so each
// translation unit that includes this gets its own copy; include it only where kernels read them.

#include <cuda_fp16.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include <cstdint>
#include <ggml/ggml-common.h>

namespace cookillm::cuda::ggml {

// The 6-bit scale and min of sub-block j of a Q4_K or Q5_K super-block. From get_scale_min_k4 in
// ggml/src/ggml-cuda/dequantize.cuh of llama.cpp.
static __device__ __forceinline__ void get_scale_min_k4(int j, const std::uint8_t* q,
                                                        std::uint8_t& d, std::uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

} // namespace cookillm::cuda::ggml
