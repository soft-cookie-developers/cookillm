// The float32 kernels of the Qwen4 decode path on the host backend, each against a direct
// statement of what ggml computes. The stateful kernels run several steps and are checked against
// the same computation over the whole sequence at once, so the state carried between steps is
// what is under test.

#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/attention_f16kv.hpp"
#include "kernels/embedding.hpp"
#include "kernels/f32_activation.hpp"
#include "kernels/f32_linear.hpp"
#include "kernels/f32_norm.hpp"
#include "kernels/f32_rope.hpp"
#include "kernels/gated_delta_f32.hpp"
#include "kernels/ggml_matvec.hpp"
#include "kernels/hyper_connection.hpp"
#include "kernels/moe_routing.hpp"
#include "kernels/ngram_embedding.hpp"

#include <algorithm>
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

TensorView f32(std::vector<float>& data, Dims shape) {
  return view(data, DType::kF32, shape);
}

TensorView i32(std::vector<std::int32_t>& data, Dims shape) {
  return view(data, DType::kI32, shape);
}

std::vector<float> random_values(std::size_t count, std::uint32_t seed, float scale = 1.0f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, scale);
  std::vector<float> values(count);
  for (float& v : values) {
    v = normal(rng);
  }
  return values;
}

float silu(float x) {
  return x / (1.0f + std::exp(-x));
}

float sigmoid(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}

// Every value within `tolerance` of the reference, relative to the reference's largest magnitude:
// the kernels and these references sum in different orders.
void expect_near_all(const std::vector<float>& got, const std::vector<float>& want,
                     float tolerance = 1e-5f) {
  ASSERT_EQ(got.size(), want.size());
  float scale = 0.0f;
  for (const float w : want) {
    scale = std::max(scale, std::abs(w));
  }
  for (std::size_t i = 0; i < got.size(); ++i) {
    ASSERT_NEAR(got[i], want[i], tolerance * std::max(scale, 1.0f)) << "at " << i;
  }
}

TEST(F32Linear, WidensBf16WeightsAndSumsInFloat32) {
  HostBackend backend;
  const int n = 3, rows = 5, cols = 70;
  std::vector<float> in = random_values(n * cols, 1);
  std::vector<float> wide = random_values(rows * cols, 2);
  std::vector<std::uint16_t> weight;
  for (float& w : wide) {
    weight.push_back(float_to_bf16_bits(w));
    w = bf16_bits_to_float(weight.back());
  }
  std::vector<float> out(n * rows);
  ASSERT_TRUE(f32_linear(backend, f32(out, {n, rows}), f32(in, {n, cols}),
                         view(weight, DType::kBF16, {rows, cols}))
                  .is_ok());
  std::vector<float> want(n * rows);
  for (int t = 0; t < n; ++t) {
    for (int r = 0; r < rows; ++r) {
      double sum = 0;
      for (int c = 0; c < cols; ++c) {
        sum += static_cast<double>(in[t * cols + c]) * wide[r * cols + c];
      }
      want[t * rows + r] = static_cast<float>(sum);
    }
  }
  expect_near_all(out, want);
}

TEST(RmsNormF32, NormsStridedRowsWithPerGroupWeights) {
  HostBackend backend;
  // Two groups of 4 taken from rows 12 wide (as heads out of a wider projection).
  const int n = 2, groups = 2, dim = 4, width = 12;
  std::vector<float> in = random_values(n * width, 3);
  std::vector<float> weight = random_values(groups * dim, 4);
  std::vector<float> out(n * groups * dim);
  const TensorView strided = TensorView::strided(in.data() + 2, DType::kF32, {n, groups, dim},
                                                 {width, 5, 1}, Device::kHost)
                                 .value();
  ASSERT_TRUE(
      rms_norm_f32(backend, f32(out, {n, groups, dim}), strided, f32(weight, {groups, dim}), 1e-6f)
          .is_ok());
  std::vector<float> want;
  for (int t = 0; t < n; ++t) {
    for (int g = 0; g < groups; ++g) {
      const float* x = in.data() + 2 + t * width + g * 5;
      double ss = 0;
      for (int i = 0; i < dim; ++i) {
        ss += static_cast<double>(x[i]) * x[i];
      }
      const double scale = 1.0 / std::sqrt(ss / dim + 1e-6);
      for (int i = 0; i < dim; ++i) {
        want.push_back(static_cast<float>(x[i] * scale * weight[g * dim + i]));
      }
    }
  }
  expect_near_all(out, want);
}

TEST(RmsNormSigmoidGatedF32, GatesTheNormedRowBySigmoid) {
  HostBackend backend;
  const int n = 1, groups = 2, dim = 8;
  std::vector<float> in = random_values(n * groups * dim, 5);
  std::vector<float> gate = random_values(n * groups * dim, 6);
  std::vector<float> weight = random_values(dim, 7);
  std::vector<float> out(in.size());
  ASSERT_TRUE(rms_norm_sigmoid_gated_f32(backend, f32(out, {n, groups, dim}),
                                         f32(in, {n, groups, dim}), f32(gate, {n, groups, dim}),
                                         f32(weight, {dim}), 1e-6f)
                  .is_ok());
  std::vector<float> want;
  for (int g = 0; g < groups; ++g) {
    double ss = 0;
    for (int i = 0; i < dim; ++i) {
      ss += static_cast<double>(in[g * dim + i]) * in[g * dim + i];
    }
    const double scale = 1.0 / std::sqrt(ss / dim + 1e-6);
    for (int i = 0; i < dim; ++i) {
      want.push_back(
          static_cast<float>(in[g * dim + i] * scale * weight[i] * sigmoid(gate[g * dim + i])));
    }
  }
  expect_near_all(out, want);
}

TEST(F32Activation, SwigluAndSigmoidMul) {
  HostBackend backend;
  std::vector<float> gate = random_values(12, 8, 3.0f);
  std::vector<float> up = random_values(12, 9);
  std::vector<float> out(12);
  ASSERT_TRUE(swiglu_f32(backend, f32(out, {3, 4}), f32(gate, {3, 4}), f32(up, {3, 4})).is_ok());
  for (int i = 0; i < 12; ++i) {
    EXPECT_FLOAT_EQ(out[i], silu(gate[i]) * up[i]);
  }
  ASSERT_TRUE(
      sigmoid_mul_f32(backend, f32(out, {1, 3, 4}), f32(up, {1, 3, 4}), f32(gate, {1, 3, 4}))
          .is_ok());
  for (int i = 0; i < 12; ++i) {
    EXPECT_FLOAT_EQ(out[i], up[i] * sigmoid(gate[i]));
  }
}

// The q8_1 form a mixer's norm, low-rank activation and mix write beside their output is
// quantize_q8_1 of that output; rows whose length is not a multiple of 32 are refused.
TEST(HyperConnection, KernelsWriteTheQ81FormOfTheirOutput) {
  HostBackend backend;
  const int n = 2, hc = 4, dim = 64, low_rank = 32;
  const auto q8_bytes = [](int rows, int cols) {
    return std::vector<std::uint8_t>(static_cast<std::size_t>(rows * cols / 32 * kQ8_1BlockBytes));
  };
  const auto q8_view = [](std::vector<std::uint8_t>& bytes, int rows) {
    return view(bytes, DType::kU8, Dims({rows, static_cast<std::int64_t>(bytes.size()) / rows}));
  };
  const auto expect_quantized = [&](std::vector<std::uint8_t>& got, std::vector<float>& values,
                                    int rows) {
    std::vector<std::uint8_t> want(got.size());
    const auto cols = static_cast<std::int64_t>(values.size()) / rows;
    ASSERT_TRUE(quantize_q8_1(backend, q8_view(want, rows), f32(values, {rows, cols})).is_ok());
    EXPECT_EQ(got, want);
  };

  std::vector<float> streams = random_values(n * hc * dim, 40);
  std::vector<float> weight = random_values(hc * dim, 41);
  std::vector<float> xn(n * hc * dim);
  std::vector<std::uint8_t> xn_q8 = q8_bytes(n, hc * dim);
  ASSERT_TRUE(rms_norm_f32(backend, f32(xn, {n, hc, dim}), f32(streams, {n, hc, dim}),
                           f32(weight, {hc, dim}), 1e-6f, q8_view(xn_q8, n))
                  .is_ok());
  expect_quantized(xn_q8, xn, n);

  std::vector<float> proj = random_values(n * (low_rank + hc), 42);
  std::vector<float> lo(n * low_rank);
  std::vector<float> inject(n * hc);
  std::vector<std::uint8_t> lo_q8 = q8_bytes(n, low_rank);
  ASSERT_TRUE(hc_low_rank(backend, f32(lo, {n, low_rank}), f32(inject, {n, hc}),
                          f32(proj, {n, low_rank + hc}), hc, q8_view(lo_q8, n))
                  .is_ok());
  expect_quantized(lo_q8, lo, n);

  std::vector<float> gate = random_values(n * hc * dim, 43);
  std::vector<float> mixed(n * dim);
  std::vector<std::uint8_t> mixed_q8 = q8_bytes(n, dim);
  ASSERT_TRUE(hc_mix(backend, f32(mixed, {n, dim}), f32(xn, {n, hc, dim}), f32(gate, {n, hc, dim}),
                     q8_view(mixed_q8, n))
                  .is_ok());
  expect_quantized(mixed_q8, mixed, n);

  // A q8_1 form of the wrong size, and rows of 20 values, which q8_1 does not divide.
  std::vector<std::uint8_t> short_q8 = q8_bytes(n, dim - 32);
  EXPECT_FALSE(hc_mix(backend, f32(mixed, {n, dim}), f32(xn, {n, hc, dim}), f32(gate, {n, hc, dim}),
                      q8_view(short_q8, n))
                   .is_ok());
  std::vector<float> odd(n * 20);
  std::vector<float> odd_proj(n * 20);
  std::vector<std::uint8_t> odd_q8(static_cast<std::size_t>(n * kQ8_1BlockBytes));
  EXPECT_FALSE(hc_low_rank(backend, f32(odd, {n, 20}), TensorView(), f32(odd_proj, {n, 20}), hc,
                           q8_view(odd_q8, n))
                   .is_ok());
}

TEST(HyperConnection, CombineNormIsCombineThenNorm) {
  HostBackend backend;
  const int n = 2, hc = 4, dim = 64;
  std::vector<float> res = random_values(n * hc * dim, 50);
  std::vector<float> res_apart = res;
  std::vector<float> block = random_values(n * dim, 51);
  std::vector<float> inject = random_values(n * hc, 52);
  std::vector<float> weight = random_values(dim, 53);
  std::vector<float> xn(n * hc * dim);
  std::vector<float> xn_apart(n * hc * dim);
  std::vector<std::uint8_t> q8(static_cast<std::size_t>(n * hc * dim / 32 * kQ8_1BlockBytes));
  std::vector<std::uint8_t> q8_apart(q8.size());
  const Dims q8_shape({n, hc * dim / 32 * kQ8_1BlockBytes});
  ASSERT_TRUE(hc_combine_norm(backend, f32(res, {n, hc, dim}), f32(block, {n, dim}),
                              f32(inject, {n, hc}), f32(xn, {n, hc, dim}), f32(weight, {1, dim}),
                              1e-6f, view(q8, DType::kU8, q8_shape))
                  .is_ok());
  ASSERT_TRUE(
      hc_combine(backend, f32(res_apart, {n, hc, dim}), f32(block, {n, dim}), f32(inject, {n, hc}))
          .is_ok());
  ASSERT_TRUE(rms_norm_f32(backend, f32(xn_apart, {n, hc, dim}), f32(res_apart, {n, hc, dim}),
                           f32(weight, {1, dim}), 1e-6f, view(q8_apart, DType::kU8, q8_shape))
                  .is_ok());
  EXPECT_EQ(res, res_apart);
  EXPECT_EQ(xn, xn_apart);
  EXPECT_EQ(q8, q8_apart);
  // A weight for 3 of the 4 streams.
  std::vector<float> three(3 * dim);
  EXPECT_FALSE(hc_combine_norm(backend, f32(res, {n, hc, dim}), f32(block, {n, dim}),
                               f32(inject, {n, hc}), f32(xn, {n, hc, dim}), f32(three, {3, dim}),
                               1e-6f)
                   .is_ok());
}

TEST(HyperConnection, ExpandMixAndCombine) {
  HostBackend backend;
  const int n = 2, hc = 4, dim = 3, low_rank = 5;
  std::vector<float> x = random_values(n * dim, 10);
  std::vector<float> res(n * hc * dim);
  ASSERT_TRUE(hc_expand(backend, f32(res, {n, hc, dim}), f32(x, {n, dim})).is_ok());
  for (int t = 0; t < n; ++t) {
    for (int s = 0; s < hc; ++s) {
      for (int i = 0; i < dim; ++i) {
        EXPECT_EQ(res[(t * hc + s) * dim + i], x[t * dim + i]);
      }
    }
  }

  std::vector<float> streams = random_values(n * hc * dim, 12);
  std::vector<float> paired(n * hc * 2 * dim);
  ASSERT_TRUE(
      hc_pair(backend, f32(paired, {n, hc, 2 * dim}), f32(x, {n, dim}), f32(streams, {n, hc, dim}))
          .is_ok());
  for (int t = 0; t < n; ++t) {
    for (int s = 0; s < hc; ++s) {
      for (int i = 0; i < dim; ++i) {
        EXPECT_EQ(paired[(t * hc + s) * 2 * dim + i], x[t * dim + i]);
        EXPECT_EQ(paired[(t * hc + s) * 2 * dim + dim + i], streams[(t * hc + s) * dim + i]);
      }
    }
  }

  std::vector<float> proj = random_values(n * (low_rank + hc), 11);
  std::vector<float> lo(n * low_rank);
  std::vector<float> inject(n * hc);
  ASSERT_TRUE(hc_low_rank(backend, f32(lo, {n, low_rank}), f32(inject, {n, hc}),
                          f32(proj, {n, low_rank + hc}), hc)
                  .is_ok());
  for (int t = 0; t < n; ++t) {
    for (int i = 0; i < low_rank; ++i) {
      EXPECT_FLOAT_EQ(lo[t * low_rank + i], silu(proj[t * (low_rank + hc) + i] / hc));
    }
    for (int s = 0; s < hc; ++s) {
      EXPECT_FLOAT_EQ(inject[t * hc + s], proj[t * (low_rank + hc) + low_rank + s] / hc);
    }
  }
  // Without an inject the projection holds the low-rank values only.
  std::vector<float> head_proj = random_values(n * low_rank, 12);
  ASSERT_TRUE(
      hc_low_rank(backend, f32(lo, {n, low_rank}), TensorView(), f32(head_proj, {n, low_rank}), hc)
          .is_ok());
  EXPECT_FLOAT_EQ(lo[3], silu(head_proj[3] / hc));

  std::vector<float> gate = random_values(n * hc * dim, 13);
  std::vector<float> mixed(n * dim);
  ASSERT_TRUE(hc_mix(backend, f32(mixed, {n, dim}), f32(res, {n, hc, dim}), f32(gate, {n, hc, dim}))
                  .is_ok());
  std::vector<float> want(n * dim, 0.0f);
  for (int t = 0; t < n; ++t) {
    for (int i = 0; i < dim; ++i) {
      double sum = 0;
      for (int s = 0; s < hc; ++s) {
        const int at = (t * hc + s) * dim + i;
        sum += res[at] * sigmoid(gate[at]);
      }
      want[t * dim + i] = static_cast<float>(sum / hc);
    }
  }
  expect_near_all(mixed, want);

  std::vector<float> block = random_values(n * dim, 14);
  std::vector<float> before = res;
  ASSERT_TRUE(
      hc_combine(backend, f32(res, {n, hc, dim}), f32(block, {n, dim}), f32(inject, {n, hc}))
          .is_ok());
  for (int t = 0; t < n; ++t) {
    for (int s = 0; s < hc; ++s) {
      for (int i = 0; i < dim; ++i) {
        const int at = (t * hc + s) * dim + i;
        EXPECT_FLOAT_EQ(res[at],
                        before[at] + block[t * dim + i] * 2.0f * sigmoid(inject[t * hc + s]));
      }
    }
  }
}

TEST(MoeRoute, PicksTheLargestFirstWithTiesToTheLowerIdAndNormalizes) {
  HostBackend backend;
  // Experts 1 and 3 tie; the lower id goes first.
  std::vector<float> logits = {0.5f, 2.0f, -1.0f, 2.0f, 1.0f, /**/ 0, 0, 0, 0, 0};
  std::vector<std::int32_t> ids(2 * 3, -7);
  std::vector<float> weights(2 * 3);
  ASSERT_TRUE(
      moe_route(backend, i32(ids, {2, 3}), f32(weights, {2, 3}), f32(logits, {2, 5})).is_ok());
  EXPECT_EQ(ids, (std::vector<std::int32_t>{1, 3, 4, /**/ 0, 1, 2}));
  const float e2 = std::exp(2.0f), e1 = std::exp(1.0f);
  EXPECT_FLOAT_EQ(weights[0], e2 / (2 * e2 + e1));
  EXPECT_FLOAT_EQ(weights[2], e1 / (2 * e2 + e1));
  EXPECT_FLOAT_EQ(weights[3], 1.0f / 3.0f);
}

TEST(MoeCombine, SumsTheWeightedExpertsAndTheGatedSharedExpert) {
  HostBackend backend;
  const int n = 2, k = 3, dim = 4;
  std::vector<float> experts = random_values(n * k * dim, 15);
  std::vector<float> weights = random_values(n * k, 16);
  std::vector<float> shared = random_values(n * dim, 17);
  std::vector<float> shared_logit = random_values(n, 18);
  std::vector<float> out(n * dim);
  ASSERT_TRUE(moe_combine(backend, f32(out, {n, dim}), f32(experts, {n, k, dim}),
                          f32(weights, {n, k}), f32(shared, {n, dim}), f32(shared_logit, {n, 1}))
                  .is_ok());
  std::vector<float> want;
  for (int t = 0; t < n; ++t) {
    for (int i = 0; i < dim; ++i) {
      double sum = 0;
      for (int e = 0; e < k; ++e) {
        sum += weights[t * k + e] * experts[(t * k + e) * dim + i];
      }
      want.push_back(static_cast<float>(sum + sigmoid(shared_logit[t]) * shared[t * dim + i]));
    }
  }
  expect_near_all(out, want);
}

TEST(Conv1dSiluF32, StepsEqualTheConvolutionOverTheWholeSequence) {
  HostBackend backend;
  const int channels = 3, width = 4, steps = 6;
  std::vector<float> weight = random_values(channels * width, 19);
  std::vector<float> sequence = random_values(steps * channels, 20);
  // Slot 1 of 2; slot 0 must stay untouched.
  std::vector<float> state(2 * channels * (width - 1), 0.0f);
  std::fill(state.begin(), state.begin() + channels * (width - 1), 9.0f);
  std::vector<std::int32_t> slots = {1};
  for (int t = 0; t < steps; ++t) {
    std::vector<float> in(sequence.begin() + t * channels, sequence.begin() + (t + 1) * channels);
    std::vector<float> out(channels);
    ASSERT_TRUE(conv1d_silu_f32(backend, f32(out, {1, channels}), f32(in, {1, channels}),
                                f32(state, {2, channels, width - 1}),
                                f32(weight, {channels, width}), i32(slots, {1}))
                    .is_ok());
    for (int c = 0; c < channels; ++c) {
      double sum = 0;
      for (int j = 0; j < width; ++j) {
        const int at = t - (width - 1 - j);
        sum +=
            at < 0 ? 0.0 : static_cast<double>(weight[c * width + j]) * sequence[at * channels + c];
      }
      EXPECT_NEAR(out[c], silu(static_cast<float>(sum)), 1e-5f) << "step " << t;
    }
  }
  EXPECT_EQ(state[0], 9.0f);
}

TEST(NgramConvAdd, DilatedStepsEqualTheConvolutionOverTheWholeSequence) {
  HostBackend backend;
  const int channels = 2, width = 4, dilation = 3, steps = 12;
  const int history = (width - 1) * dilation;
  std::vector<float> weight = random_values(channels * width, 21);
  std::vector<float> sequence = random_values(steps * channels, 22);
  std::vector<float> gated = random_values(steps * channels, 23);
  std::vector<float> state(channels * history, 0.0f);
  std::vector<std::int32_t> slots = {0};
  for (int t = 0; t < steps; ++t) {
    std::vector<float> in(sequence.begin() + t * channels, sequence.begin() + (t + 1) * channels);
    std::vector<float> g(gated.begin() + t * channels, gated.begin() + (t + 1) * channels);
    std::vector<float> streams(channels, 1.0f);
    ASSERT_TRUE(ngram_conv_add(backend, f32(streams, {1, channels}), f32(g, {1, channels}),
                               f32(in, {1, channels}), f32(state, {1, channels, history}),
                               f32(weight, {channels, width}), dilation, i32(slots, {1}))
                    .is_ok());
    for (int c = 0; c < channels; ++c) {
      double sum = 0;
      for (int j = 0; j < width; ++j) {
        const int at = t - (width - 1 - j) * dilation;
        sum +=
            at < 0 ? 0.0 : static_cast<double>(weight[c * width + j]) * sequence[at * channels + c];
      }
      EXPECT_NEAR(streams[c], 1.0f + g[c] + silu(static_cast<float>(sum)), 1e-5f) << "step " << t;
    }
  }
}

TEST(NgramGate, GatesTheValuePerStreamBySignedRootScore) {
  HostBackend backend;
  const int hc = 2, dim = 4;
  std::vector<float> key = random_values(hc * dim, 24);
  std::vector<float> query = random_values(hc * dim, 25);
  // Stream 1 scores exactly zero, where ggml_sgn gives 0 and the gate is one half.
  std::fill(key.begin() + dim, key.end(), 0.0f);
  std::vector<float> value = random_values(dim, 26);
  std::vector<float> gated(hc * dim);
  ASSERT_TRUE(ngram_gate(backend, f32(gated, {1, hc, dim}), f32(key, {1, hc, dim}),
                         f32(query, {1, hc, dim}), f32(value, {1, dim}))
                  .is_ok());
  for (int s = 0; s < hc; ++s) {
    double score = 0;
    for (int i = 0; i < dim; ++i) {
      score += static_cast<double>(key[s * dim + i]) * query[s * dim + i];
    }
    score /= std::sqrt(static_cast<double>(dim));
    const double sign = score > 0 ? 1.0 : (score < 0 ? -1.0 : 0.0);
    const double root = std::sqrt(std::max(std::abs(score), 1e-6));
    const auto gate = static_cast<float>(1.0 / (1.0 + std::exp(-sign * root)));
    for (int i = 0; i < dim; ++i) {
      EXPECT_NEAR(gated[s * dim + i], value[i] * gate, 1e-6f) << "stream " << s;
    }
  }
}

TEST(RopeNeoxF32, RotatesPairsHalfTheRotaryWidthApartAndPassesTheRest) {
  HostBackend backend;
  const int heads = 2, dim = 8, rotary = 4;
  std::vector<float> x = random_values(heads * dim, 27);
  const std::vector<float> before = x;
  std::vector<std::int32_t> positions = {7};
  ASSERT_TRUE(rope_neox_f32(backend, f32(x, {1, heads, dim}), i32(positions, {1}), rotary, 10000.0f)
                  .is_ok());
  for (int h = 0; h < heads; ++h) {
    for (int i = 0; i < rotary / 2; ++i) {
      const double theta = 7.0 * std::pow(10000.0, -2.0 * i / rotary);
      const float a = before[h * dim + i];
      const float b = before[h * dim + i + rotary / 2];
      EXPECT_NEAR(x[h * dim + i], a * std::cos(theta) - b * std::sin(theta), 1e-5f);
      EXPECT_NEAR(x[h * dim + i + rotary / 2], a * std::sin(theta) + b * std::cos(theta), 1e-5f);
    }
    for (int i = rotary; i < dim; ++i) {
      EXPECT_EQ(x[h * dim + i], before[h * dim + i]);
    }
  }
}

TEST(AttentionF16kv, AttendsEveryWrittenPositionWithFloat16KeysAndValues) {
  HostBackend backend;
  const int heads = 4, kv_heads = 2, dim = 32, capacity = 5, steps = 4;
  std::vector<std::uint16_t> k_cache(2 * capacity * kv_heads * dim, 0x7e00);
  std::vector<std::uint16_t> v_cache(k_cache.size(), 0x7e00);
  std::vector<float> keys = random_values(steps * kv_heads * dim, 28);
  std::vector<float> values = random_values(steps * kv_heads * dim, 29);
  std::vector<std::int32_t> slots = {1};
  const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
  for (int t = 0; t < steps; ++t) {
    std::vector<std::int32_t> positions = {t};
    std::vector<float> k(keys.begin() + t * kv_heads * dim,
                         keys.begin() + (t + 1) * kv_heads * dim);
    std::vector<float> v(values.begin() + t * kv_heads * dim,
                         values.begin() + (t + 1) * kv_heads * dim);
    const Dims cache_shape({2, capacity, kv_heads, dim});
    ASSERT_TRUE(write_kv_f16(backend, view(k_cache, DType::kF16, cache_shape),
                             view(v_cache, DType::kF16, cache_shape), f32(k, {1, kv_heads, dim}),
                             f32(v, {1, kv_heads, dim}), i32(slots, {1}), i32(positions, {1}))
                    .is_ok());
    std::vector<float> q = random_values(heads * dim, 30 + t);
    std::vector<float> out(heads * dim);
    std::vector<std::uint8_t> workspace(
        static_cast<std::size_t>(attention_decode_workspace_bytes(1, heads, dim)));
    ASSERT_TRUE(attention_decode_f16kv(backend, f32(out, {1, heads, dim}), f32(q, {1, heads, dim}),
                                       view(k_cache, DType::kF16, cache_shape),
                                       view(v_cache, DType::kF16, cache_shape), i32(slots, {1}),
                                       i32(positions, {1}), scale,
                                       view(workspace, DType::kU8,
                                            Dims({static_cast<std::int64_t>(workspace.size())})))
                    .is_ok());
    const auto rounded = [](float f) { return f16_bits_to_float(float_to_f16_bits(f)); };
    std::vector<float> want;
    for (int h = 0; h < heads; ++h) {
      const int g = h / (heads / kv_heads);
      std::vector<double> score(t + 1);
      double top = -INFINITY;
      for (int p = 0; p <= t; ++p) {
        double dot = 0;
        for (int i = 0; i < dim; ++i) {
          dot += static_cast<double>(q[h * dim + i]) * rounded(keys[(p * kv_heads + g) * dim + i]);
        }
        score[p] = dot * scale;
        top = std::max(top, score[p]);
      }
      double total = 0;
      for (double& s : score) {
        s = std::exp(s - top);
        total += s;
      }
      for (int i = 0; i < dim; ++i) {
        double sum = 0;
        for (int p = 0; p <= t; ++p) {
          sum += score[p] / total * rounded(values[(p * kv_heads + g) * dim + i]);
        }
        want.push_back(static_cast<float>(sum));
      }
    }
    expect_near_all(out, want);
  }
}

TEST(GatedDeltaStepF32, StepsFollowTheDeltaRuleWithTiledKeyHeads) {
  HostBackend backend;
  const int key_heads = 2, value_heads = 4, d = 4, steps = 3;
  const int width = 2 * key_heads * d + value_heads * d;
  std::vector<float> dt_bias = random_values(value_heads, 31);
  std::vector<float> a = {-0.5f, -1.0f, -2.0f, -0.25f};
  // Value head 3 has alpha + dt_bias past 20, where softplus is linear.
  dt_bias[3] = 30.0f;
  std::vector<float> state(2 * value_heads * d * d, 0.0f);
  std::vector<std::int32_t> slots = {1};
  // The reference state per value head, S[j][i].
  std::vector<double> ref(value_heads * d * d, 0.0);
  for (int t = 0; t < steps; ++t) {
    std::vector<float> conv = random_values(width, 40 + t);
    std::vector<float> beta_alpha = random_values(2 * value_heads, 50 + t);
    std::vector<float> out(value_heads * d);
    ASSERT_TRUE(gated_delta_step_f32(backend, f32(out, {1, value_heads, d}), f32(conv, {1, width}),
                                     f32(beta_alpha, {1, 2 * value_heads}),
                                     f32(dt_bias, {value_heads}), f32(a, {value_heads}),
                                     f32(state, {2, value_heads, d, d}), i32(slots, {1}), key_heads,
                                     1e-6f)
                    .is_ok());
    const auto l2 = [&](int offset) {
      std::vector<double> v(d);
      double ss = 0;
      for (int i = 0; i < d; ++i) {
        ss += static_cast<double>(conv[offset + i]) * conv[offset + i];
      }
      for (int i = 0; i < d; ++i) {
        v[i] = conv[offset + i] / std::sqrt(ss + 1e-6);
      }
      return v;
    };
    std::vector<float> want;
    for (int h = 0; h < value_heads; ++h) {
      const int kh = h % key_heads;
      const std::vector<double> q = l2(kh * d);
      const std::vector<double> k = l2(key_heads * d + kh * d);
      const double beta = 1.0 / (1.0 + std::exp(-beta_alpha[h]));
      const double x = beta_alpha[value_heads + h] + dt_bias[h];
      const double g = (x > 20.0 ? x : std::log1p(std::exp(x))) * a[h];
      double* s = ref.data() + h * d * d;
      for (int e = 0; e < d * d; ++e) {
        s[e] *= std::exp(g);
      }
      for (int j = 0; j < d; ++j) {
        double sk = 0;
        for (int i = 0; i < d; ++i) {
          sk += s[j * d + i] * k[i];
        }
        const double delta = (conv[2 * key_heads * d + h * d + j] - sk) * beta;
        for (int i = 0; i < d; ++i) {
          s[j * d + i] += delta * k[i];
        }
      }
      for (int j = 0; j < d; ++j) {
        double sq = 0;
        for (int i = 0; i < d; ++i) {
          sq += s[j * d + i] * q[i];
        }
        want.push_back(static_cast<float>(sq / std::sqrt(static_cast<double>(d))));
      }
    }
    expect_near_all(out, want);
  }
  // Slot 0 was never named.
  EXPECT_TRUE(std::all_of(state.begin(), state.begin() + value_heads * d * d,
                          [](float v) { return v == 0.0f; }));
}

TEST(EmbedBf16F32, WidensTheRowsAndMarksAnOutOfRangeIdWithNaN) {
  HostBackend backend;
  std::vector<std::uint16_t> table;
  for (const float v : {1.0f, 2.0f, -3.0f, 0.5f, 4.0f, -0.25f}) {
    table.push_back(float_to_bf16_bits(v));
  }
  std::vector<std::int32_t> ids = {2, 0, 3};
  std::vector<float> out(3 * 2);
  ASSERT_TRUE(
      embed_bf16_f32(backend, f32(out, {3, 2}), i32(ids, {3}), view(table, DType::kBF16, {3, 2}))
          .is_ok());
  EXPECT_EQ(out[0], 4.0f);
  EXPECT_EQ(out[1], -0.25f);
  EXPECT_EQ(out[2], 1.0f);
  EXPECT_TRUE(std::isnan(out[4]) && std::isnan(out[5]));
}

} // namespace
} // namespace cookillm
