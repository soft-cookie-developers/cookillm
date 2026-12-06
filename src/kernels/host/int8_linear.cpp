#include "kernels/host/int8_linear.hpp"

#include "core/half.hpp"

#include <cstdint>
#include <vector>

namespace cookillm::host {

void int8_linear(const TensorView& out, const TensorView& in, const Int8Linear& weights) {
  const std::int64_t rows = in.shape()[0];
  const std::int64_t in_features = weights.in_features;
  const std::int64_t out_features = weights.out_features;
  const std::int64_t groups = in_features / weights.group_size;
  const auto* x = static_cast<const std::uint16_t*>(in.data());
  const auto* words = static_cast<const std::uint32_t*>(weights.weight.data());
  const auto* scale_bits = static_cast<const std::uint16_t*>(weights.scales.data());
  auto* y = static_cast<std::uint16_t*>(out.data());

  std::vector<float> activations(static_cast<std::size_t>(rows * in_features));
  for (std::size_t i = 0; i < activations.size(); ++i) {
    activations[i] = bf16_bits_to_float(x[i]);
  }
  const std::int64_t group_size = weights.group_size;
  std::vector<float> row_weights(static_cast<std::size_t>(in_features));
  for (std::int64_t o = 0; o < out_features; ++o) {
    // The scale is converted once per group.
    for (std::int64_t g = 0; g < groups; ++g) {
      const float scale =
          bf16_bits_to_float(float_to_bf16_bits(f16_bits_to_float(scale_bits[o * groups + g])));
      for (std::int64_t j = g * group_size; j < (g + 1) * group_size; ++j) {
        const std::uint32_t word = words[o * (in_features / 4) + j / 4];
        const int q = static_cast<int>((word >> (8 * (j % 4))) & 0xFFu) - 128;
        row_weights[static_cast<std::size_t>(j)] =
            bf16_bits_to_float(float_to_bf16_bits(static_cast<float>(q) * scale));
      }
    }
    for (std::int64_t r = 0; r < rows; ++r) {
      const float* a = activations.data() + r * in_features;
      float sum = 0.0f;
      for (std::int64_t j = 0; j < in_features; ++j) {
        sum += row_weights[static_cast<std::size_t>(j)] * a[j];
      }
      y[r * out_features + o] = float_to_bf16_bits(sum);
    }
  }
}

} // namespace cookillm::host
