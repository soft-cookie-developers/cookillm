#pragma once

// q4_0 blocks on the device (kernels/q4_0.hpp), with the roundings of host/q4_0_block.hpp: each
// product and sum rounded on its own.

#include "kernels/q4_0.hpp"

#include <cstdint>

#include <cuda_fp16.h>

namespace cookillm::cuda {

// Quantizes 32 values held one per lane of a warp, lane i holding value i, into the q4_0 block
// at `block`.
__device__ inline void quantize_q4_0_warp(float x, std::uint8_t* block) {
  const int lane = threadIdx.x % 32;
  // The value of largest magnitude, the lowest lane on a tie.
  float amax = fabsf(x);
  float vmax = x;
  int at = lane;
  for (int offset = 16; offset > 0; offset /= 2) {
    const float other_amax = __shfl_xor_sync(0xffffffffu, amax, offset);
    const float other_vmax = __shfl_xor_sync(0xffffffffu, vmax, offset);
    const int other_at = __shfl_xor_sync(0xffffffffu, at, offset);
    if (other_amax > amax || (other_amax == amax && other_at < at)) {
      amax = other_amax;
      vmax = other_vmax;
      at = other_at;
    }
  }
  if (amax == 0.0f) {
    vmax = 0.0f;
  }
  const float d = __fdiv_rn(vmax, -8.0f);
  const float id = d != 0.0f ? __frcp_rn(d) : 0.0f;
  const float shifted = __fadd_rn(__fmul_rn(x, id), 8.5f);
  const int q = min(15, static_cast<int>(static_cast<std::int8_t>(shifted)));
  const int high = __shfl_down_sync(0xffffffffu, q, 16);
  if (lane < 16) {
    block[2 + lane] = static_cast<std::uint8_t>(q | (high << 4));
  }
  if (lane == 0) {
    *reinterpret_cast<__half*>(block) = __float2half_rn(d);
  }
}

// Value i (0 to 31) of the q4_0 block at `block`.
__device__ inline float q4_0_value(const std::uint8_t* block, int i) {
  const float d = __half2float(*reinterpret_cast<const __half*>(block));
  const int q = (block[2 + i % 16] >> (4 * (i / 16))) & 0xF;
  return __fmul_rn(static_cast<float>(q - 8), d);
}

} // namespace cookillm::cuda
