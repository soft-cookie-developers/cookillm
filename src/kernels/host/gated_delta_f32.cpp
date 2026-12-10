#include "kernels/host/gated_delta_f32.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace cookillm::host {
namespace {

Status check_slot(std::int32_t slot, std::int64_t count) {
  if (slot < 0 || slot >= count) {
    return Status(StatusCode::kInvalidArgument, "slot " + std::to_string(slot) +
                                                    " is outside the state's " +
                                                    std::to_string(count) + " slots");
  }
  return Status::ok();
}

// x / sqrt(sum(x^2) + eps), into `out`.
void l2_normalize(const float* x, float* out, std::int64_t dim, float eps) {
  float sum = 0.0f;
  for (std::int64_t i = 0; i < dim; ++i) {
    sum += x[i] * x[i];
  }
  const float inv = 1.0f / std::sqrt(sum + eps);
  for (std::int64_t i = 0; i < dim; ++i) {
    out[i] = x[i] * inv;
  }
}

} // namespace

Status conv1d_silu_f32(const TensorView& out, const TensorView& in, const TensorView& state,
                       const TensorView& weight, const TensorView& slots, const TensorView& after) {
  const std::int64_t n = in.shape()[0];
  const std::int64_t channels = in.shape()[1];
  const std::int64_t width = weight.shape()[1];
  const std::int64_t history = width - 1;
  const auto* x = static_cast<const float*>(in.data());
  const auto* w = static_cast<const float*>(weight.data());
  const auto* slot_ids = static_cast<const std::int32_t*>(slots.data());
  auto* s = static_cast<float*>(state.data());
  auto* y = static_cast<float*>(out.data());
  auto* saved = after.rank() != 0 ? static_cast<float*>(after.data()) : nullptr;
  for (std::int64_t t = 0; t < n; ++t) {
    COOKILLM_RETURN_IF_ERROR(check_slot(slot_ids[t], state.shape()[0]));
    for (std::int64_t c = 0; c < channels; ++c) {
      float* h = s + (slot_ids[t] * channels + c) * history;
      const float xc = x[t * in.strides()[0] + c];
      float sum = 0.0f;
      for (std::int64_t j = 0; j < history; ++j) {
        sum += w[c * width + j] * h[j];
      }
      sum += w[c * width + history] * xc;
      y[t * channels + c] = sum / (1.0f + std::exp(-sum));
      for (std::int64_t j = 0; j + 1 < history; ++j) {
        h[j] = h[j + 1];
      }
      h[history - 1] = xc;
    }
    if (saved != nullptr) {
      const float* from = s + slot_ids[t] * channels * history;
      std::copy(from, from + channels * history, saved + t * channels * history);
    }
  }
  return Status::ok();
}

Status gated_delta_step_f32(const TensorView& out, const TensorView& conv,
                            const TensorView& beta_alpha, const TensorView& dt_bias,
                            const TensorView& a, const TensorView& state, const TensorView& slots,
                            std::int64_t key_heads, float eps, const TensorView& history) {
  const std::int64_t n = out.shape()[0];
  const std::int64_t value_heads = out.shape()[1];
  const std::int64_t dim = out.shape()[2];
  const std::int64_t width = conv.shape()[1];
  const auto* x = static_cast<const float*>(conv.data());
  const auto* ba = static_cast<const float*>(beta_alpha.data());
  const auto* bias = static_cast<const float*>(dt_bias.data());
  const auto* decay = static_cast<const float*>(a.data());
  const auto* slot_ids = static_cast<const std::int32_t*>(slots.data());
  auto* s_all = static_cast<float*>(state.data());
  auto* y = static_cast<float*>(out.data());
  const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
  std::vector<float> q(static_cast<std::size_t>(dim));
  std::vector<float> k(static_cast<std::size_t>(dim));
  std::vector<float> d(static_cast<std::size_t>(dim));
  for (std::int64_t t = 0; t < n; ++t) {
    COOKILLM_RETURN_IF_ERROR(check_slot(slot_ids[t], state.shape()[0]));
    const float* row = x + t * width;
    for (std::int64_t h = 0; h < value_heads; ++h) {
      const std::int64_t kh = h % key_heads;
      l2_normalize(row + kh * dim, q.data(), dim, eps);
      l2_normalize(row + (key_heads + kh) * dim, k.data(), dim, eps);
      const float* v = row + 2 * key_heads * dim + h * dim;
      const float beta = 1.0f / (1.0f + std::exp(-ba[t * 2 * value_heads + h]));
      const float z = ba[t * 2 * value_heads + value_heads + h] + bias[h];
      const float softplus = z > 20.0f ? z : std::log1p(std::exp(z));
      const float g = std::exp(softplus * decay[h]);
      float* s = s_all + ((slot_ids[t] * value_heads + h) * dim) * dim;
      for (std::int64_t i = 0; i < dim * dim; ++i) {
        s[i] *= g;
      }
      for (std::int64_t j = 0; j < dim; ++j) {
        float dot = 0.0f;
        for (std::int64_t i = 0; i < dim; ++i) {
          dot += s[j * dim + i] * k[static_cast<std::size_t>(i)];
        }
        d[static_cast<std::size_t>(j)] = (v[j] - dot) * beta;
      }
      for (std::int64_t j = 0; j < dim; ++j) {
        for (std::int64_t i = 0; i < dim; ++i) {
          s[j * dim + i] += k[static_cast<std::size_t>(i)] * d[static_cast<std::size_t>(j)];
        }
      }
      for (std::int64_t j = 0; j < dim; ++j) {
        float dot = 0.0f;
        for (std::int64_t i = 0; i < dim; ++i) {
          dot += s[j * dim + i] * q[static_cast<std::size_t>(i)];
        }
        y[(t * value_heads + h) * dim + j] = dot * scale;
      }
    }
    if (history.rank() != 0) {
      const std::int64_t size = value_heads * dim * dim;
      const float* from = s_all + slot_ids[t] * size;
      std::copy(from, from + size, static_cast<float*>(history.data()) + t * size);
    }
  }
  return Status::ok();
}

} // namespace cookillm::host
