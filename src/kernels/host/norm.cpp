#include "kernels/host/norm.hpp"

#include "core/half.hpp"

#include <cmath>
#include <cstdint>

namespace cookillm::host {
namespace {

float bf16(float value) {
  return bf16_bits_to_float(float_to_bf16_bits(value));
}

// 1 / sqrt(mean(x^2) + eps) of one row, summed in float32.
float inverse_rms(const std::uint16_t* x, std::int64_t dim, float eps) {
  float sum = 0.0f;
  for (std::int64_t i = 0; i < dim; ++i) {
    const float v = bf16_bits_to_float(x[i]);
    sum += v * v;
  }
  return 1.0f / std::sqrt(sum / static_cast<float>(dim) + eps);
}

} // namespace

void rms_norm(const TensorView& out, const TensorView& in, const TensorView& weight, float eps) {
  const std::int64_t rows = in.shape()[0];
  const std::int64_t dim = in.shape()[1];
  const std::int64_t in_stride = in.strides()[0];
  const auto* x = static_cast<const std::uint16_t*>(in.data());
  const auto* w = static_cast<const std::uint16_t*>(weight.data());
  auto* y = static_cast<std::uint16_t*>(out.data());
  for (std::int64_t r = 0; r < rows; ++r) {
    const std::uint16_t* row = x + r * in_stride;
    const float inv = inverse_rms(row, dim, eps);
    for (std::int64_t i = 0; i < dim; ++i) {
      y[r * dim + i] =
          float_to_bf16_bits(bf16_bits_to_float(row[i]) * inv * (1.0f + bf16_bits_to_float(w[i])));
    }
  }
}

void rms_norm_gated(const TensorView& out, const TensorView& in, const TensorView& gate,
                    const TensorView& weight, float eps) {
  const std::int64_t rows = in.shape()[0];
  const std::int64_t dim = in.shape()[1];
  const auto* x = static_cast<const std::uint16_t*>(in.data());
  const auto* g = static_cast<const std::uint16_t*>(gate.data());
  const auto* w = static_cast<const std::uint16_t*>(weight.data());
  auto* y = static_cast<std::uint16_t*>(out.data());
  for (std::int64_t r = 0; r < rows; ++r) {
    const std::uint16_t* row = x + r * in.strides()[0];
    const std::uint16_t* gate_row = g + r * gate.strides()[0];
    const float inv = inverse_rms(row, dim, eps);
    for (std::int64_t i = 0; i < dim; ++i) {
      const float normed = bf16(bf16_bits_to_float(row[i]) * inv);
      const float weighted = bf16(bf16_bits_to_float(w[i]) * normed);
      const float z = bf16_bits_to_float(gate_row[i]);
      const float silu = z / (1.0f + std::exp(-z));
      y[r * dim + i] = float_to_bf16_bits(weighted * silu);
    }
  }
}

} // namespace cookillm::host
