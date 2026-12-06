#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/dense_linear.hpp"
#include "kernels/gated_delta.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

template <typename T> TensorView view(std::vector<T>& data, DType dtype, Dims shape) {
  return TensorView::contiguous(data.data(), dtype, shape, Device::kHost).value();
}

std::vector<std::uint16_t> bf16(const std::vector<float>& values) {
  std::vector<std::uint16_t> bits;
  for (const float v : values) {
    bits.push_back(float_to_bf16_bits(v));
  }
  return bits;
}

float value(std::uint16_t bits) {
  return bf16_bits_to_float(bits);
}

TEST(Bf16Linear, SumsInFloat32AndRoundsOnce) {
  HostBackend backend;
  std::vector<std::uint16_t> in = bf16({1, 2, 3, -1, 0.5f, 4});
  std::vector<std::uint16_t> weight = bf16({1, 1, 1, 0.25f, -2, 1});
  std::vector<std::uint16_t> out(4);
  ASSERT_TRUE(bf16_linear(backend, view(out, DType::kBF16, {2, 2}), view(in, DType::kBF16, {2, 3}),
                          view(weight, DType::kBF16, {2, 3}))
                  .is_ok());
  EXPECT_EQ(value(out[0]), 6.0f);
  EXPECT_EQ(value(out[1]), 0.25f - 4 + 3);
  EXPECT_EQ(value(out[2]), 3.5f);
  EXPECT_EQ(value(out[3]), -0.25f - 1 + 4);
  EXPECT_EQ(bf16_linear(backend, view(out, DType::kBF16, {2, 2}), view(in, DType::kBF16, {2, 3}),
                        view(weight, DType::kBF16, {3, 2}))
                .message(),
            "bf16_linear: out [2,2], in [2,3] and weight [3,2] do not agree");
}

TEST(CausalConv1dUpdate, ConvolvesTheHistoryThenKeepsTheNewInput) {
  HostBackend backend;
  // 2 channels, width 3 (2 inputs of history), 2 slots; row 0 uses slot 1, row 1 is padding.
  std::vector<std::uint16_t> state = bf16({9, 9, 9, 9, /**/ 1, 2, 3, 4});
  std::vector<std::uint16_t> weight = bf16({0.5f, 1, 2, -1, 0, 1});
  std::vector<std::uint16_t> in = bf16({0.25f, -3, 7, 7});
  std::vector<std::int32_t> slots = {1, -1};
  std::vector<std::uint16_t> out(4, 0xffff);
  ASSERT_TRUE(
      causal_conv1d_update(backend, view(out, DType::kBF16, {2, 2}), view(in, DType::kBF16, {2, 2}),
                           view(state, DType::kBF16, {2, 2, 2}), view(weight, DType::kBF16, {2, 3}),
                           view(slots, DType::kI32, {2}))
          .is_ok());
  const auto silu = [](float x) { return x / (1.0f + std::exp(-x)); };
  EXPECT_EQ(out[0], float_to_bf16_bits(silu(0.5f * 1 + 1 * 2 + 2 * 0.25f)));
  EXPECT_EQ(out[1], float_to_bf16_bits(silu(-1 * 3 + 0 * 4 + 1 * -3)));
  EXPECT_EQ(value(out[2]), 0.0f);
  EXPECT_EQ(value(out[3]), 0.0f);
  // Slot 1 keeps its newest input and the new one; slot 0, padding only, is untouched.
  EXPECT_EQ(state, bf16({9, 9, 9, 9, /**/ 2, 0.25f, 4, -3}));

  slots = {2, -1};
  EXPECT_EQ(causal_conv1d_update(backend, view(out, DType::kBF16, {2, 2}),
                                 view(in, DType::kBF16, {2, 2}),
                                 view(state, DType::kBF16, {2, 2, 2}),
                                 view(weight, DType::kBF16, {2, 3}), view(slots, DType::kI32, {2}))
                .message(),
            "causal_conv1d_update: slot 2 of row 0 is beyond the state's 2");
}

// The gated delta rule in float64 for one sequence, as the kernel's comment states it.
struct DeltaReference {
  int key_heads, value_heads, key_dim, value_dim;
  std::vector<double> state; // [value_heads, value_dim, key_dim]

  std::vector<double> step(const std::vector<std::uint16_t>& qkv, float a, float b, float a_log,
                           float dt_bias, int hv_count) {
    std::vector<double> out;
    for (int hv = 0; hv < hv_count; ++hv) {
      const int h = hv / (value_heads / key_heads);
      std::vector<double> q(static_cast<std::size_t>(key_dim));
      std::vector<double> k(q.size());
      double qs = 0.0;
      double ks = 0.0;
      for (int i = 0; i < key_dim; ++i) {
        q[static_cast<std::size_t>(i)] = value(qkv[static_cast<std::size_t>(h * key_dim + i)]);
        k[static_cast<std::size_t>(i)] =
            value(qkv[static_cast<std::size_t>((key_heads + h) * key_dim + i)]);
        qs += q[static_cast<std::size_t>(i)] * q[static_cast<std::size_t>(i)];
        ks += k[static_cast<std::size_t>(i)] * k[static_cast<std::size_t>(i)];
      }
      for (int i = 0; i < key_dim; ++i) {
        q[static_cast<std::size_t>(i)] /= std::sqrt(qs + 1e-6) * std::sqrt(double(key_dim));
        k[static_cast<std::size_t>(i)] /= std::sqrt(ks + 1e-6);
      }
      const double decay = std::exp(-std::exp(double(a_log)) * std::log1p(std::exp(a + dt_bias)));
      const double beta = value(float_to_bf16_bits(1.0f / (1.0f + std::exp(-b))));
      for (int v = 0; v < value_dim; ++v) {
        double* s = state.data() + (hv * value_dim + v) * key_dim;
        double kv = 0.0;
        for (int i = 0; i < key_dim; ++i) {
          s[i] *= decay;
          kv += s[i] * k[static_cast<std::size_t>(i)];
        }
        const double vv =
            value(qkv[static_cast<std::size_t>(2 * key_heads * key_dim + hv * value_dim + v)]);
        const double u = (vv - kv) * beta;
        double o = 0.0;
        for (int i = 0; i < key_dim; ++i) {
          s[i] += u * k[static_cast<std::size_t>(i)];
          o += s[i] * q[static_cast<std::size_t>(i)];
        }
        out.push_back(o);
      }
    }
    return out;
  }
};

TEST(GatedDeltaRuleDecode, CarriesTheStateFromStepToStep) {
  HostBackend backend;
  std::mt19937 generator(11);
  std::normal_distribution<float> normal;
  // 1 key head of 4 over 2 value heads of 3, one sequence in slot 1 of 2, three steps.
  constexpr int kKeyHeads = 1, kValueHeads = 2, kKeyDim = 4, kValueDim = 3;
  constexpr int kWidth = 2 * kKeyHeads * kKeyDim + kValueHeads * kValueDim;
  std::vector<float> state(2 * kValueHeads * kValueDim * kKeyDim, 0.0f);
  std::vector<std::uint16_t> a_log = bf16({0.5f, -1.0f});
  std::vector<std::uint16_t> dt_bias = bf16({0.25f, 1.0f});
  DeltaReference reference{kKeyHeads, kValueHeads, kKeyDim, kValueDim,
                           std::vector<double>(kValueHeads * kValueDim * kKeyDim, 0.0)};
  std::vector<std::int32_t> slots = {1};
  for (int step = 0; step < 3; ++step) {
    std::vector<std::uint16_t> qkv(kWidth);
    for (auto& bits : qkv) {
      bits = float_to_bf16_bits(normal(generator));
    }
    std::vector<std::uint16_t> a = bf16({normal(generator), normal(generator)});
    std::vector<std::uint16_t> b = bf16({normal(generator), normal(generator)});
    std::vector<std::uint16_t> out(kValueHeads * kValueDim);
    ASSERT_TRUE(gated_delta_rule_decode(
                    backend, view(out, DType::kBF16, {1, kValueHeads, kValueDim}),
                    view(qkv, DType::kBF16, {1, kWidth}), view(a, DType::kBF16, {1, kValueHeads}),
                    view(b, DType::kBF16, {1, kValueHeads}),
                    view(a_log, DType::kBF16, {kValueHeads}),
                    view(dt_bias, DType::kBF16, {kValueHeads}),
                    view(state, DType::kF32, {2, kValueHeads, kValueDim, kKeyDim}),
                    view(slots, DType::kI32, {1}), 1.0f / std::sqrt(float(kKeyDim)))
                    .is_ok());
    // Step every value head with its own a and b.
    std::vector<double> expected;
    for (int hv = 0; hv < kValueHeads; ++hv) {
      DeltaReference head{
          kKeyHeads, 1, kKeyDim, kValueDim,
          std::vector<double>(reference.state.begin() + hv * kValueDim * kKeyDim,
                              reference.state.begin() + (hv + 1) * kValueDim * kKeyDim)};
      std::vector<std::uint16_t> head_qkv(qkv.begin(), qkv.begin() + 2 * kKeyDim);
      head_qkv.insert(head_qkv.end(), qkv.begin() + 2 * kKeyDim + hv * kValueDim,
                      qkv.begin() + 2 * kKeyDim + (hv + 1) * kValueDim);
      const std::vector<double> o = head.step(head_qkv, value(a[static_cast<std::size_t>(hv)]),
                                              value(b[static_cast<std::size_t>(hv)]),
                                              value(a_log[static_cast<std::size_t>(hv)]),
                                              value(dt_bias[static_cast<std::size_t>(hv)]), 1);
      expected.insert(expected.end(), o.begin(), o.end());
      std::copy(head.state.begin(), head.state.end(),
                reference.state.begin() + hv * kValueDim * kKeyDim);
    }
    for (std::size_t i = 0; i < out.size(); ++i) {
      EXPECT_NEAR(value(out[i]), expected[i], std::abs(expected[i]) / 128 + 1e-6)
          << "step " << step << ", " << i;
    }
  }
  // Slot 0 was never named; slot 1 holds the carried state.
  const std::size_t per_slot = kValueHeads * kValueDim * kKeyDim;
  for (std::size_t i = 0; i < per_slot; ++i) {
    EXPECT_EQ(state[i], 0.0f);
    EXPECT_NEAR(state[per_slot + i], reference.state[i], 1e-5 * (1 + std::abs(reference.state[i])));
  }
}

TEST(GatedDeltaRuleDecode, LeavesPaddingRowsAtZeroAndChecksShapes) {
  HostBackend backend;
  std::vector<float> state(1 * 2 * 3 * 4, 1.0f);
  std::vector<std::uint16_t> qkv(14, float_to_bf16_bits(1.0f));
  std::vector<std::uint16_t> gates(2, 0);
  std::vector<std::uint16_t> heads(2, 0);
  std::vector<std::int32_t> slots = {-1};
  std::vector<std::uint16_t> out(6, 0xffff);
  ASSERT_TRUE(gated_delta_rule_decode(
                  backend, view(out, DType::kBF16, {1, 2, 3}), view(qkv, DType::kBF16, {1, 14}),
                  view(gates, DType::kBF16, {1, 2}), view(gates, DType::kBF16, {1, 2}),
                  view(heads, DType::kBF16, {2}), view(heads, DType::kBF16, {2}),
                  view(state, DType::kF32, {1, 2, 3, 4}), view(slots, DType::kI32, {1}), 0.5f)
                  .is_ok());
  EXPECT_EQ(out, std::vector<std::uint16_t>(6, 0));
  EXPECT_EQ(state, std::vector<float>(24, 1.0f));

  std::vector<std::uint16_t> narrow(13);
  EXPECT_EQ(gated_delta_rule_decode(
                backend, view(out, DType::kBF16, {1, 2, 3}), view(narrow, DType::kBF16, {1, 13}),
                view(gates, DType::kBF16, {1, 2}), view(gates, DType::kBF16, {1, 2}),
                view(heads, DType::kBF16, {2}), view(heads, DType::kBF16, {2}),
                view(state, DType::kF32, {1, 2, 3, 4}), view(slots, DType::kI32, {1}), 0.5f)
                .message(),
            "gated_delta_rule_decode: qkv has shape [1,13], which does not hold 2 value heads of 3 "
            "after q and k in a whole number of key heads of 4 that divides them");
}

} // namespace
} // namespace cookillm
