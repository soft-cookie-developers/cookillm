#pragma once

// IEEE 754 binary16 and bfloat16 on the host, for reading and writing 16-bit tensors without a
// compiler half type.

#include <cstdint>

namespace cookillm {

// Exact conversion of a binary16 bit pattern to float, including subnormals, infinities and NaN.
float f16_bits_to_float(std::uint16_t bits);

// Exact conversion of a bfloat16 bit pattern to float.
float bf16_bits_to_float(std::uint16_t bits);

// Rounds a float to the nearest bfloat16, ties to even, as CUDA's __float2bfloat16_rn does.
// Infinities stay infinite and NaN stays NaN.
std::uint16_t float_to_bf16_bits(float value);

} // namespace cookillm
