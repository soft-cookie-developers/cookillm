#include "kernels/host/int4_linear.hpp"

#include "core/half.hpp"

#include <cstdint>
#include <vector>

namespace cookillm::host {

void int4_linear(const TensorView& out, const TensorView& in, const Int4Linear& weights) {
  const std::int64_t rows = in.shape()[0];
  const std::int64_t in_features = weights.in_features;
  const std::int64_t out_features = weights.out_features;
  const std::int64_t groups = in_features / weights.group_size;

  const auto* x = static_cast<const std::uint16_t*>(in.data());
  const auto* words = static_cast<const std::uint32_t*>(weights.weight.data());
  const auto* scale_bits = static_cast<const std::uint16_t*>(weights.scales.data());
  auto* y = static_cast<std::uint16_t*>(out.data());

  std::vector<float> w_row(static_cast<std::size_t>(in_features));
  for (std::int64_t o = 0; o < out_features; ++o) {
    // Dequantize one output feature's weights the way Marlin does: bf16 scale, bf16 product.
    for (std::int64_t i = 0; i < in_features; ++i) {
      const std::uint32_t word = words[o * (in_features / 8) + i / 8];
      const int q = static_cast<int>((word >> (4 * (i % 8))) & 0xFu) - 8;
      const float scale = bf16_bits_to_float(
          float_to_bf16_bits(f16_bits_to_float(scale_bits[o * groups + i / weights.group_size])));
      w_row[static_cast<std::size_t>(i)] =
          bf16_bits_to_float(float_to_bf16_bits(static_cast<float>(q) * scale));
    }
    for (std::int64_t r = 0; r < rows; ++r) {
      float sum = 0.0f;
      for (std::int64_t i = 0; i < in_features; ++i) {
        sum += bf16_bits_to_float(x[r * in_features + i]) * w_row[static_cast<std::size_t>(i)];
      }
      y[r * out_features + o] = float_to_bf16_bits(sum);
    }
  }
}

} // namespace cookillm::host
