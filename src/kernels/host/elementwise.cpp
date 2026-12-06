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

void sigmoid_gate_mul(const TensorView& out, const TensorView& x, const TensorView& gate) {
  const std::int64_t rows = out.shape()[0];
  const std::int64_t cols = out.shape()[1];
  const auto* values = static_cast<const std::uint16_t*>(x.data());
  const auto* gates = static_cast<const std::uint16_t*>(gate.data());
  auto* y = static_cast<std::uint16_t*>(out.data());
  for (std::int64_t r = 0; r < rows; ++r) {
    for (std::int64_t c = 0; c < cols; ++c) {
      const float z = bf16_bits_to_float(gates[r * gate.strides()[0] + c]);
      const float sigmoid = bf16_bits_to_float(float_to_bf16_bits(1.0f / (1.0f + std::exp(-z))));
      y[r * cols + c] = float_to_bf16_bits(bf16_bits_to_float(values[r * cols + c]) * sigmoid);
    }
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
