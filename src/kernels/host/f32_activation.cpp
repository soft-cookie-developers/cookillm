#include "kernels/host/f32_activation.hpp"

#include <cmath>
#include <cstdint>

namespace cookillm::host {

void swiglu_f32(const TensorView& out, const TensorView& gate, const TensorView& up) {
  const auto* g = static_cast<const float*>(gate.data());
  const auto* u = static_cast<const float*>(up.data());
  auto* y = static_cast<float*>(out.data());
  for (std::int64_t i = 0; i < out.numel(); ++i) {
    const float z = g[i];
    y[i] = z / (1.0f + std::exp(-z)) * u[i];
  }
}

void sigmoid_mul_f32(const TensorView& out, const TensorView& x, const TensorView& gate) {
  const std::int64_t n = out.shape()[0];
  const std::int64_t groups = out.shape()[1];
  const std::int64_t dim = out.shape()[2];
  const auto* v = static_cast<const float*>(x.data());
  const auto* z = static_cast<const float*>(gate.data());
  auto* y = static_cast<float*>(out.data());
  for (std::int64_t t = 0; t < n; ++t) {
    for (std::int64_t g = 0; g < groups; ++g) {
      const float* gate_row = z + t * gate.strides()[0] + g * gate.strides()[1];
      const std::int64_t base = (t * groups + g) * dim;
      for (std::int64_t i = 0; i < dim; ++i) {
        y[base + i] = v[base + i] * (1.0f / (1.0f + std::exp(-gate_row[i])));
      }
    }
  }
}

} // namespace cookillm::host
