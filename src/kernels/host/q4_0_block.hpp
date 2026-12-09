#pragma once

// Quantizing and reading q4_0 blocks on the host (kernels/q4_0.hpp), with the roundings of the
// CUDA side: each product and sum rounded on its own.

#include "core/half.hpp"
#include "kernels/q4_0.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace cookillm::host {

// Writes the 32 values at x as the q4_0 block at `block`.
inline void quantize_q4_0_block(const float* x, std::uint8_t* block) {
  float amax = 0.0f;
  float vmax = 0.0f;
  for (int j = 0; j < kQ4_0BlockValues; ++j) {
    if (amax < std::fabs(x[j])) {
      amax = std::fabs(x[j]);
      vmax = x[j];
    }
  }
  const float d = vmax / -8.0f;
  const float id = d != 0.0f ? 1.0f / d : 0.0f;
  const std::uint16_t d_bits = float_to_f16_bits(d);
  std::memcpy(block, &d_bits, 2);
  const auto nibble = [&](float value) {
    const float scaled = value * id;
    const float shifted = scaled + 8.5f;
    return static_cast<std::uint8_t>(
        std::min(15, static_cast<int>(static_cast<std::int8_t>(shifted))));
  };
  for (int j = 0; j < kQ4_0BlockValues / 2; ++j) {
    block[2 + j] = static_cast<std::uint8_t>(nibble(x[j]) | (nibble(x[j + 16]) << 4));
  }
}

// Value i (0 to 31) of the q4_0 block at `block`.
inline float q4_0_value(const std::uint8_t* block, int i) {
  std::uint16_t d_bits = 0;
  std::memcpy(&d_bits, block, 2);
  const int q = (block[2 + i % 16] >> (4 * (i / 16))) & 0xF;
  return static_cast<float>(q - 8) * f16_bits_to_float(d_bits);
}

} // namespace cookillm::host
