#include "kernels/host/gated_delta.hpp"

#include "core/half.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace cookillm::host {
namespace {

float load(const std::uint16_t* bits, std::int64_t i) {
  return bf16_bits_to_float(bits[i]);
}

// The slot of row t, or an error when it is past the state's count.
Status check_slot(const char* kernel, std::int32_t slot, std::int64_t slots, std::int64_t t) {
  if (slot >= slots) {
    return Status(StatusCode::kOutOfRange, std::string(kernel) + ": slot " + std::to_string(slot) +
                                               " of row " + std::to_string(t) +
                                               " is beyond the state's " + std::to_string(slots));
  }
  return Status::ok();
}

// x / sqrt(|x|^2 + 1e-6), in float32.
void l2_normalize(std::vector<float>& x) {
  float sum = 0.0f;
  for (const float v : x) {
    sum += v * v;
  }
  const float norm = std::sqrt(sum + 1e-6f);
  for (float& v : x) {
    v = v / norm;
  }
}

} // namespace

Status causal_conv1d_update(const TensorView& out, const TensorView& in, const TensorView& state,
                            const TensorView& weight, const TensorView& slots) {
  const std::int64_t tokens = out.shape()[0];
  const std::int64_t channels = out.shape()[1];
  const std::int64_t width = weight.shape()[1];
  const std::int64_t history = width - 1;
  const auto* x = static_cast<const std::uint16_t*>(in.data());
  const auto* w = static_cast<const std::uint16_t*>(weight.data());
  auto* s = static_cast<std::uint16_t*>(state.data());
  auto* y = static_cast<std::uint16_t*>(out.data());
  const auto* slot_of = static_cast<const std::int32_t*>(slots.data());
  for (std::int64_t t = 0; t < tokens; ++t) {
    COOKILLM_RETURN_IF_ERROR(check_slot("causal_conv1d_update", slot_of[t], state.shape()[0], t));
  }
  for (std::int64_t t = 0; t < tokens; ++t) {
    const std::int32_t slot = slot_of[t];
    for (std::int64_t c = 0; c < channels; ++c) {
      std::uint16_t& y_bits = y[t * channels + c];
      if (slot < 0) {
        y_bits = 0;
        continue;
      }
      std::uint16_t* window = s + (slot * channels + c) * history;
      const std::uint16_t newest = x[t * in.strides()[0] + c];
      float acc = 0.0f;
      for (std::int64_t j = 0; j < history; ++j) {
        acc += load(w, c * width + j) * load(window, j);
      }
      acc += load(w, c * width + history) * bf16_bits_to_float(newest);
      y_bits = float_to_bf16_bits(acc / (1.0f + std::exp(-acc)));
      for (std::int64_t j = 0; j + 1 < history; ++j) {
        window[j] = window[j + 1];
      }
      window[history - 1] = newest;
    }
  }
  return Status::ok();
}

Status gated_delta_rule_decode(const TensorView& out, const TensorView& qkv, const TensorView& a,
                               const TensorView& b, const TensorView& a_log,
                               const TensorView& dt_bias, const TensorView& state,
                               const TensorView& slots, std::int64_t key_heads, float scale) {
  const std::int64_t tokens = out.shape()[0];
  const std::int64_t value_heads = out.shape()[1];
  const std::int64_t value_dim = out.shape()[2];
  const std::int64_t key_dim = state.shape()[3];
  const std::int64_t group = value_heads / key_heads;
  const auto* mixed = static_cast<const std::uint16_t*>(qkv.data());
  const auto* a_bits = static_cast<const std::uint16_t*>(a.data());
  const auto* b_bits = static_cast<const std::uint16_t*>(b.data());
  const auto* a_log_bits = static_cast<const std::uint16_t*>(a_log.data());
  const auto* dt_bits = static_cast<const std::uint16_t*>(dt_bias.data());
  auto* s = static_cast<float*>(state.data());
  auto* y = static_cast<std::uint16_t*>(out.data());
  const auto* slot_of = static_cast<const std::int32_t*>(slots.data());
  for (std::int64_t t = 0; t < tokens; ++t) {
    COOKILLM_RETURN_IF_ERROR(
        check_slot("gated_delta_rule_decode", slot_of[t], state.shape()[0], t));
  }
  std::vector<float> q(static_cast<std::size_t>(key_dim));
  std::vector<float> k(static_cast<std::size_t>(key_dim));
  for (std::int64_t t = 0; t < tokens; ++t) {
    const std::int32_t slot = slot_of[t];
    const std::uint16_t* row = mixed + t * qkv.strides()[0];
    for (std::int64_t hv = 0; hv < value_heads; ++hv) {
      std::uint16_t* y_row = y + (t * value_heads + hv) * value_dim;
      if (slot < 0) {
        std::fill(y_row, y_row + value_dim, std::uint16_t{0});
        continue;
      }
      const std::int64_t h = hv / group;
      for (std::int64_t i = 0; i < key_dim; ++i) {
        q[static_cast<std::size_t>(i)] = load(row, h * key_dim + i);
        k[static_cast<std::size_t>(i)] = load(row, (key_heads + h) * key_dim + i);
      }
      l2_normalize(q);
      l2_normalize(k);
      for (float& v : q) {
        v *= scale;
      }
      const float x = load(a_bits, t * value_heads + hv) + load(dt_bits, hv);
      const float softplus = x <= 20.0f ? std::log(1.0f + std::exp(x)) : x;
      const float decay = std::exp(-std::exp(load(a_log_bits, hv)) * softplus);
      const float beta = bf16_bits_to_float(
          float_to_bf16_bits(1.0f / (1.0f + std::exp(-load(b_bits, t * value_heads + hv)))));
      const std::uint16_t* v_row = row + 2 * key_heads * key_dim + hv * value_dim;
      float* head = s + ((slot * value_heads + hv) * value_dim) * key_dim;
      for (std::int64_t vi = 0; vi < value_dim; ++vi) {
        float* srow = head + vi * key_dim;
        float kv = 0.0f;
        for (std::int64_t i = 0; i < key_dim; ++i) {
          srow[i] *= decay;
          kv += srow[i] * k[static_cast<std::size_t>(i)];
        }
        const float u = (load(v_row, vi) - kv) * beta;
        float o = 0.0f;
        for (std::int64_t i = 0; i < key_dim; ++i) {
          srow[i] += u * k[static_cast<std::size_t>(i)];
          o += srow[i] * q[static_cast<std::size_t>(i)];
        }
        y_row[vi] = float_to_bf16_bits(o);
      }
    }
  }
  return Status::ok();
}

} // namespace cookillm::host
