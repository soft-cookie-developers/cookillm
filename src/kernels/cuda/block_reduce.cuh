#pragma once

// Summing one float per thread across a thread block.

namespace cookillm::cuda {

// The sum of `value` over all threads of the block, returned to every thread. blockDim.x must be a
// multiple of 32 and at most 1024. Every thread of the block must call it.
__device__ inline float block_sum(float value) {
  __shared__ float warp_sums[32];
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (lane == 0) {
    warp_sums[warp] = value;
  }
  __syncthreads();
  const int warps = blockDim.x / 32;
  value = lane < warps ? warp_sums[lane] : 0.0f;
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  // warp_sums may be written again by a later call only after every thread has read it here.
  __syncthreads();
  return value;
}

} // namespace cookillm::cuda
