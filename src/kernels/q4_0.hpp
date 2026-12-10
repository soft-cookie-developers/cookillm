#pragma once

// llama.cpp's q4_0 block, the layout of a 4-bit key/value cache: 32 values as an f16 scale d
// followed by 16 bytes, byte j holding value j in its low nibble and value j + 16 in its high one.
// Value i is (q_i - 8) * d. Quantizing a block takes the value of largest magnitude (the first
// one, on a tie), vmax, and sets d = vmax / -8 and q_i = min(15, trunc(x_i / d + 8.5)), as
// ggml-cuda's quantize_f32_q4_0_block does.

#include <cstdint>

namespace cookillm {

inline constexpr std::int64_t kQ4_0BlockValues = 32;
inline constexpr std::int64_t kQ4_0BlockBytes = 18;

// Bytes of `values` values in q4_0 blocks; values is a multiple of 32.
inline constexpr std::int64_t q4_0_bytes(std::int64_t values) {
  return values / kQ4_0BlockValues * kQ4_0BlockBytes;
}

// Values held by `bytes` bytes of q4_0 blocks.
inline constexpr std::int64_t q4_0_values(std::int64_t bytes) {
  return bytes / kQ4_0BlockBytes * kQ4_0BlockValues;
}

} // namespace cookillm
