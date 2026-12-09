#pragma once

// The host side of cuda/warp_hadamard.cuh: the orthonormal Walsh-Hadamard transform of x[0, n)
// in independent blocks of `block` values, with the same butterflies in the same order.

#include <cmath>
#include <cstdint>

namespace cookillm::host {

inline void hadamard_blocks(float* x, std::int64_t n, std::int64_t block) {
  for (std::int64_t start = 0; start < n; start += block) {
    float* b = x + start;
    for (std::int64_t s = 1; s < block; s *= 2) {
      for (std::int64_t i = 0; i < block; ++i) {
        if ((i & s) == 0) {
          const float lo = b[i];
          const float hi = b[i + s];
          b[i] = lo + hi;
          b[i + s] = lo - hi;
        }
      }
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(block));
    for (std::int64_t i = 0; i < block; ++i) {
      b[i] *= scale;
    }
  }
}

} // namespace cookillm::host
