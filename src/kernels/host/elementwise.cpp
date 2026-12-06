#include "kernels/host/elementwise.hpp"

#include "core/half.hpp"

#include <cmath>
#include <cstdint>

namespace cookillm::host {

void silu_mul(const TensorView& out, const TensorView& gate, const TensorView& up) {
  const auto* g = static_cast<const std::uint16_t*>(gate.data());
  const auto* u = static_cast<const std::uint16_t*>(up.data());
  auto* y = static_cast<std::uint16_t*>(out.data());
  for (std::int64_t i = 0; i < out.numel(); ++i) {
    const float z = bf16_bits_to_float(g[i]);
    y[i] = float_to_bf16_bits(z / (1.0f + std::exp(-z)) * bf16_bits_to_float(u[i]));
  }
}

void add(const TensorView& out, const TensorView& a, const TensorView& b) {
  const auto* x = static_cast<const std::uint16_t*>(a.data());
  const auto* z = static_cast<const std::uint16_t*>(b.data());
  auto* y = static_cast<std::uint16_t*>(out.data());
  for (std::int64_t i = 0; i < out.numel(); ++i) {
    y[i] = float_to_bf16_bits(bf16_bits_to_float(x[i]) + bf16_bits_to_float(z[i]));
  }
}

} // namespace cookillm::host
