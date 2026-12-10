#include "kernels/host/ngram_embedding.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace cookillm::host {

void ngram_gate(const TensorView& gated, const TensorView& key, const TensorView& query,
                const TensorView& value) {
  const std::int64_t n = key.shape()[0];
  const std::int64_t hc = key.shape()[1];
  const std::int64_t dim = key.shape()[2];
  const auto* k = static_cast<const float*>(key.data());
  const auto* q = static_cast<const float*>(query.data());
  const auto* v = static_cast<const float*>(value.data());
  auto* y = static_cast<float*>(gated.data());
  for (std::int64_t t = 0; t < n; ++t) {
    for (std::int64_t h = 0; h < hc; ++h) {
      const std::int64_t base = (t * hc + h) * dim;
      float s = 0.0f;
      for (std::int64_t i = 0; i < dim; ++i) {
        s += k[base + i] * q[base + i];
      }
      s *= 1.0f / std::sqrt(static_cast<float>(dim));
      const float sign = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
      const float gate =
          1.0f / (1.0f + std::exp(-(sign * std::sqrt(std::max(std::fabs(s), 1e-6f)))));
      for (std::int64_t i = 0; i < dim; ++i) {
        y[base + i] = v[t * dim + i] * gate;
      }
    }
  }
}

Status ngram_conv_add(const TensorView& streams, const TensorView& gated, const TensorView& in,
                      const TensorView& state, const TensorView& weight, std::int64_t dilation,
                      const TensorView& slots, const TensorView& after) {
  const std::int64_t n = streams.shape()[0];
  const std::int64_t channels = streams.shape()[1];
  const std::int64_t width = weight.shape()[1];
  const std::int64_t history = state.shape()[2];
  const auto* g = static_cast<const float*>(gated.data());
  const auto* x = static_cast<const float*>(in.data());
  const auto* w = static_cast<const float*>(weight.data());
  const auto* slot_ids = static_cast<const std::int32_t*>(slots.data());
  auto* s = static_cast<float*>(state.data());
  auto* y = static_cast<float*>(streams.data());
  for (std::int64_t t = 0; t < n; ++t) {
    if (slot_ids[t] < 0 || slot_ids[t] >= state.shape()[0]) {
      return Status(StatusCode::kInvalidArgument,
                    "slot " + std::to_string(slot_ids[t]) + " is outside the state");
    }
    for (std::int64_t c = 0; c < channels; ++c) {
      float* h = s + (slot_ids[t] * channels + c) * history;
      const float xc = x[t * channels + c];
      float sum = 0.0f;
      for (std::int64_t j = 0; j + 1 < width; ++j) {
        sum += w[c * width + j] * h[j * dilation];
      }
      sum += w[c * width + width - 1] * xc;
      const float silu = sum / (1.0f + std::exp(-sum));
      y[t * channels + c] += g[t * channels + c] + silu;
      for (std::int64_t j = 0; j + 1 < history; ++j) {
        h[j] = h[j + 1];
      }
      h[history - 1] = xc;
    }
    if (after.rank() != 0) {
      const float* from = s + slot_ids[t] * channels * history;
      std::copy(from, from + channels * history,
                static_cast<float*>(after.data()) + t * channels * history);
    }
  }
  return Status::ok();
}

} // namespace cookillm::host
