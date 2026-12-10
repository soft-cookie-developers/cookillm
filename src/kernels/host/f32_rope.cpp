#include "kernels/host/f32_rope.hpp"

#include <cmath>
#include <cstdint>

namespace cookillm::host {

void rope_neox_f32(const TensorView& x, const TensorView& positions, std::int64_t rotary_dim,
                   float base) {
  const std::int64_t n = x.shape()[0];
  const std::int64_t heads = x.shape()[1];
  const std::int64_t dim = x.shape()[2];
  const std::int64_t half = rotary_dim / 2;
  const float theta_scale = std::pow(base, -2.0f / static_cast<float>(rotary_dim));
  const auto* pos = static_cast<const std::int32_t*>(positions.data());
  auto* v = static_cast<float*>(x.data());
  for (std::int64_t t = 0; t < n; ++t) {
    for (std::int64_t h = 0; h < heads; ++h) {
      float* head = v + (t * heads + h) * dim;
      for (std::int64_t i = 0; i < half; ++i) {
        const float theta =
            static_cast<float>(pos[t]) * std::pow(theta_scale, static_cast<float>(i));
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const float x0 = head[i];
        const float x1 = head[i + half];
        head[i] = x0 * c - x1 * s;
        head[i + half] = x0 * s + x1 * c;
      }
    }
  }
}

} // namespace cookillm::host
