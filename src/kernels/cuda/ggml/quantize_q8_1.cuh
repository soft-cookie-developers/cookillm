#pragma once

// The q8_1 quantization of one block of activations by one warp, from quantize_q8_1 in
// ggml/src/ggml-cuda/quantize.cu of llama.cpp (commit 7c02357), copyright the ggml authors, MIT
// License (see third_party/ggml/LICENSE). Shared by the quantize_q8_1 kernel and the kernels that
// quantize the activations they produce, so that both give the same bytes.
//
// llama.cpp builds this with -use_fast_math, which turns the absolute value, the maximum and the
// divisions into their flush-to-zero and approximate forms. They are written out here as those
// instructions, so a kernel quantizes the same way whether or not its file is built with the flag.

#include <cstdint>

#include <cuda_fp16.h>

#ifndef GGML_COMMON_DECL_CUDA
#define GGML_COMMON_DECL_CUDA
#endif
#include <ggml/ggml-common.h>

namespace cookillm::cuda::ggml {

__device__ __forceinline__ float abs_ftz(float x) {
  float result;
  asm("abs.ftz.f32 %0, %1;" : "=f"(result) : "f"(x));
  return result;
}

__device__ __forceinline__ float max_ftz(float a, float b) {
  float result;
  asm("max.ftz.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
  return result;
}

__device__ __forceinline__ float div_approx_ftz(float a, float b) {
  float result;
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
  return result;
}

// Writes value `lane` of `block` from x, the value this lane holds. All 32 lanes of the warp call
// it together, lane l holding value l of the block.
__device__ __forceinline__ void quantize_q8_1_lane(float x, block_q8_1* block, int lane) {
  constexpr unsigned kFullMask = 0xffffffffu;
  float amax = abs_ftz(x);
#pragma unroll
  for (int offset = QK8_1 / 2; offset > 0; offset >>= 1) {
    amax = max_ftz(amax, __shfl_xor_sync(kFullMask, amax, offset, QK8_1));
  }
  const float d = div_approx_ftz(amax, 127.0f);
  const std::int8_t q = amax == 0.0f ? 0 : roundf(div_approx_ftz(x, d));
  const int sum = __reduce_add_sync(kFullMask, static_cast<int>(q));
  block->qs[lane] = q;
  if (lane == 0) {
    block->ds = make_half2(d, d * sum);
  }
}

} // namespace cookillm::cuda::ggml
