#include "kernels/host/dense_linear.hpp"

#include "core/half.hpp"

#include <cstdint>

namespace cookillm::host {

void bf16_linear(const TensorView& out, const TensorView& in, const TensorView& weight) {
  const std::int64_t rows = in.shape()[0];
  const std::int64_t inputs = in.shape()[1];
  const std::int64_t outputs = weight.shape()[0];
  const auto* x = static_cast<const std::uint16_t*>(in.data());
  const auto* w = static_cast<const std::uint16_t*>(weight.data());
  auto* y = static_cast<std::uint16_t*>(out.data());
  for (std::int64_t r = 0; r < rows; ++r) {
    for (std::int64_t o = 0; o < outputs; ++o) {
      float sum = 0.0f;
      for (std::int64_t i = 0; i < inputs; ++i) {
        sum += bf16_bits_to_float(x[r * inputs + i]) * bf16_bits_to_float(w[o * inputs + i]);
      }
      y[r * outputs + o] = float_to_bf16_bits(sum);
    }
  }
}

} // namespace cookillm::host
