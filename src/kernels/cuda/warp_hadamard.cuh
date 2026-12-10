#pragma once

// The orthonormal Walsh-Hadamard transform (Sylvester order, as llama.cpp's ggml_gen_hadamard
// builds it) of a warp's values, in independent blocks: a warp holds 32 * per_lane values, lane l
// holding value l + 32 m in v[m]. The butterflies run at strides 1, 2, 4 and so on, lower index
// a + b and upper a - b, and the result is scaled by 1 / sqrt(block) last; host/hadamard.hpp
// takes the same steps.

namespace cookillm::cuda {

// `block` is a power of two from 32 to 32 * per_lane.
template <int per_lane> __device__ inline void warp_hadamard(float (&v)[per_lane], int block) {
  const int lane = threadIdx.x % 32;
  for (int s = 1; s < 32 && s < block; s *= 2) {
#pragma unroll
    for (int m = 0; m < per_lane; ++m) {
      const float other = __shfl_xor_sync(0xffffffffu, v[m], s);
      v[m] = (lane & s) != 0 ? __fsub_rn(other, v[m]) : __fadd_rn(v[m], other);
    }
  }
#pragma unroll
  for (int t = 1; t < per_lane; t *= 2) {
    if (32 * t >= block) {
      break;
    }
#pragma unroll
    for (int m = 0; m < per_lane; ++m) {
      if ((m & t) == 0 && m + t < per_lane) {
        const float a = v[m];
        const float b = v[m + t];
        v[m] = __fadd_rn(a, b);
        v[m + t] = __fsub_rn(a, b);
      }
    }
  }
  const float scale = __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(block)));
#pragma unroll
  for (int m = 0; m < per_lane; ++m) {
    v[m] = __fmul_rn(v[m], scale);
  }
}

} // namespace cookillm::cuda
