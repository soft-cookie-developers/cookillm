#pragma once

// IEEE 754 binary16 and bfloat16 on the host, for reading and writing 16-bit tensors without a
// compiler half type.

#include <bit>
#include <cstdint>

namespace cookillm {

// Exact conversion of a binary16 bit pattern to float, including subnormals, infinities and NaN.
float f16_bits_to_float(std::uint16_t bits);

// Rounds a float to the nearest binary16, ties to even, as CUDA's __float2half_rn does: subnormal
// results included, overflow to infinity, NaN stays NaN.
std::uint16_t float_to_f16_bits(float value);

// The bfloat16 conversions are inline: host kernels call them once or twice per element.

// Exact conversion of a bfloat16 bit pattern to float.
inline float bf16_bits_to_float(std::uint16_t bits) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

// Rounds a float to the nearest bfloat16, ties to even, as CUDA's __float2bfloat16_rn does.
// Infinities stay infinite and NaN stays NaN.
inline std::uint16_t float_to_bf16_bits(float value) {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
    // NaN: keep the sign and force a quiet mantissa bit, so truncation cannot turn it into
    // infinity.
    return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
  }
  // Add half of the dropped part, plus one more when the kept part is odd, then truncate.
  const std::uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<std::uint16_t>((bits + rounding) >> 16);
}

} // namespace cookillm
