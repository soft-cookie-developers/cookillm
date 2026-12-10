#include "kernels/host/f32_norm.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

namespace cookillm::host {
namespace {

// 1 / sqrt(mean(x^2) + eps) of `dim` adjacent values, summed in double.
float inverse_rms(const float* row, std::int64_t dim, float eps) {
  double sum = 0.0;
  for (std::int64_t i = 0; i < dim; ++i) {
    sum += static_cast<double>(row[i]) * row[i];
  }
  return static_cast<float>(1.0 / std::sqrt(sum / static_cast<double>(dim) + eps));
}

} // namespace

void rms_norm_f32(const TensorView& out, const TensorView& in, const TensorView& weight,
                  float eps) {
  const std::int64_t n = in.shape()[0];
  const std::int64_t groups = in.shape()[1];
  const std::int64_t dim = in.shape()[2];
  const bool shared = weight.shape()[0] == 1;
  const auto* x = static_cast<const float*>(in.data());
  const auto* w = static_cast<const float*>(weight.data());
  auto* y = static_cast<float*>(out.data());
  std::vector<float> row(static_cast<std::size_t>(dim));
  for (std::int64_t t = 0; t < n; ++t) {
    for (std::int64_t g = 0; g < groups; ++g) {
      const float* src = x + t * in.strides()[0] + g * in.strides()[1];
      // Copied first: out may be the same memory as in.
      row.assign(src, src + dim);
      const float inv = inverse_rms(row.data(), dim, eps);
      const float* wg = w + (shared ? 0 : g) * dim;
      float* dst = y + (t * groups + g) * dim;
      for (std::int64_t i = 0; i < dim; ++i) {
        dst[i] = row[static_cast<std::size_t>(i)] * inv * wg[i];
      }
    }
  }
}

void rms_norm_sigmoid_gated_f32(const TensorView& out, const TensorView& in, const TensorView& gate,
                                const TensorView& weight, float eps) {
  const std::int64_t n = in.shape()[0];
  const std::int64_t groups = in.shape()[1];
  const std::int64_t dim = in.shape()[2];
  const auto* x = static_cast<const float*>(in.data());
  const auto* z = static_cast<const float*>(gate.data());
  const auto* w = static_cast<const float*>(weight.data());
  auto* y = static_cast<float*>(out.data());
  for (std::int64_t t = 0; t < n; ++t) {
    for (std::int64_t g = 0; g < groups; ++g) {
      const float* src = x + (t * groups + g) * dim;
      const float* gate_row = z + t * gate.strides()[0] + g * gate.strides()[1];
      const float inv = inverse_rms(src, dim, eps);
      float* dst = y + (t * groups + g) * dim;
      for (std::int64_t i = 0; i < dim; ++i) {
        const float sigmoid = 1.0f / (1.0f + std::exp(-gate_row[i]));
        dst[i] = src[i] * inv * w[i] * sigmoid;
      }
    }
  }
}

} // namespace cookillm::host
