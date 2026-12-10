#include "core/half.hpp"

#include <bit>

namespace cookillm {

float f16_bits_to_float(std::uint16_t bits) {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
  std::uint32_t exponent = (bits >> 10) & 0x1Fu;
  std::uint32_t mantissa = bits & 0x3FFu;

  if (exponent == 0x1Fu) {
    // Infinity or NaN: all-ones exponent, mantissa carried over.
    return std::bit_cast<float>(sign | 0x7F800000u | (mantissa << 13));
  }
  if (exponent == 0) {
    if (mantissa == 0) {
      return std::bit_cast<float>(sign);
    }
    // Subnormal: shift the mantissa up until its leading one becomes the implicit bit.
    exponent = 1;
    while ((mantissa & 0x400u) == 0) {
      mantissa <<= 1;
      --exponent;
    }
    mantissa &= 0x3FFu;
  }
  // Rebias the exponent from 15 to 127.
  const std::uint32_t float_exponent = exponent + (127 - 15);
  return std::bit_cast<float>(sign | (float_exponent << 23) | (mantissa << 13));
}

std::uint16_t float_to_f16_bits(float value) {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const auto sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
  const std::uint32_t magnitude = bits & 0x7FFFFFFFu;

  if (magnitude >= 0x7F800000u) {
    // Infinity, or NaN with a quiet mantissa bit so it cannot become infinity.
    return static_cast<std::uint16_t>(sign | 0x7C00u | (magnitude > 0x7F800000u ? 0x0200u : 0));
  }
  // At or above 65520 (the midpoint between the largest binary16, 65504, and 65536) rounds to
  // infinity.
  if (magnitude >= 0x477FF000u) {
    return static_cast<std::uint16_t>(sign | 0x7C00u);
  }

  const int exponent = static_cast<int>(magnitude >> 23) - 127;
  const std::uint32_t mantissa = (magnitude & 0x7FFFFFu) | 0x800000u;
  // Bits of the 24-bit significand dropped to fit binary16: 13 for normal results, more for
  // subnormal ones, whose last place is 2^-24.
  int shift = 13;
  std::uint32_t biased = 0;
  if (exponent < -14) {
    shift = -exponent - 1;
    if (shift > 24) {
      // Below half the smallest subnormal: rounds to zero.
      return sign;
    }
  } else {
    biased = static_cast<std::uint32_t>(exponent + 15);
  }
  const std::uint32_t kept = mantissa >> shift;
  const std::uint32_t dropped = mantissa & ((1u << shift) - 1);
  const std::uint32_t halfway = 1u << (shift - 1);
  const std::uint32_t rounded =
      kept + ((dropped > halfway || (dropped == halfway && (kept & 1))) ? 1 : 0);
  if (biased == 0) {
    // Subnormal (a carry into bit 10 makes the smallest normal, which the same bits encode).
    return static_cast<std::uint16_t>(sign | rounded);
  }
  // Normal: a carry out of the 11-bit significand moves to the next exponent, still encoded
  // correctly by adding the significand without its implicit bit.
  return static_cast<std::uint16_t>(sign | ((biased << 10) + (rounded - 0x400u)));
}

} // namespace cookillm
