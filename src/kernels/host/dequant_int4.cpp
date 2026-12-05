#include "kernels/host/dequant_int4.hpp"

#include "core/half.hpp"

#include <cstdint>

namespace cookillm::host {

void dequantize_int4(const TensorView& out, const TensorView& packed, const TensorView& scales,
                     int group_size) {
  const std::int64_t rows = out.shape()[0];
  const std::int64_t cols = out.shape()[1];
  const std::int64_t words_per_row = cols / 8;
  const std::int64_t groups_per_row = cols / group_size;

  const auto* words = static_cast<const std::uint32_t*>(packed.data());
  const auto* scale_bits = static_cast<const std::uint16_t*>(scales.data());
  auto* result = static_cast<float*>(out.data());

  for (std::int64_t r = 0; r < rows; ++r) {
    for (std::int64_t w = 0; w < words_per_row; ++w) {
      const std::uint32_t word = words[r * words_per_row + w];
      // group_size is a multiple of 8, so all eight values of a word share one scale.
      const float scale = f16_bits_to_float(scale_bits[r * groups_per_row + (w * 8) / group_size]);
      for (int i = 0; i < 8; ++i) {
        const int q = static_cast<int>((word >> (4 * i)) & 0xFu) - 8;
        result[r * cols + w * 8 + i] = static_cast<float>(q) * scale;
      }
    }
  }
}

} // namespace cookillm::host
