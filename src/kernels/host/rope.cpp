#include "kernels/host/rope.hpp"

#include "core/half.hpp"

#include <cmath>
#include <cstdint>

namespace cookillm::host {

void apply_rope(const TensorView& x, const TensorView& positions, const RopeTable& table) {
  const std::int64_t tokens = x.shape()[0];
  const std::int64_t heads = x.shape()[1];
  const int pairs = table.pairs;
  const auto* position = static_cast<const std::int32_t*>(positions.data());
  auto* base = static_cast<std::uint16_t*>(x.data());
  for (std::int64_t t = 0; t < tokens; ++t) {
    for (int j = 0; j < pairs; ++j) {
      const auto index = static_cast<std::size_t>(j);
      const float angle =
          static_cast<float>(position[t * 3 + table.axis[index]]) * table.inv_freq[index];
      const float c = std::cos(angle);
      const float s = std::sin(angle);
      for (std::int64_t h = 0; h < heads; ++h) {
        std::uint16_t* head = base + t * x.strides()[0] + h * x.strides()[1];
        const float a = bf16_bits_to_float(head[j]);
        const float b = bf16_bits_to_float(head[j + pairs]);
        head[j] = float_to_bf16_bits(a * c - b * s);
        head[j + pairs] = float_to_bf16_bits(b * c + a * s);
      }
    }
  }
}

} // namespace cookillm::host
