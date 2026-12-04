#pragma once

// IEEE 754 binary16 on the host, for reading F16 tensors without a compiler half type.

#include <cstdint>

namespace cookillm {

// Exact conversion of a binary16 bit pattern to float, including subnormals, infinities and NaN.
float f16_bits_to_float(std::uint16_t bits);

} // namespace cookillm
