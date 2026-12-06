#include "support/deltanet_bounds.hpp"

#include "support/error_bounds.hpp"
#include "support/refs.hpp"

#include <algorithm>
#include <cmath>
#include <span>

namespace cookillm::testing {
namespace {

constexpr double kEps = kF32Roundoff;

// What a stage should round to, and how far float32 arithmetic may move it before rounding.
struct Expected {
  std::vector<float> value;
  std::vector<double> noise;
};

// Bounds of one rounding: a bf16 step of the expected value plus `copies` times the arithmetic
// noise (1 against the recomputation, 2 against a reference computed in float32 as well).
std::vector<double> rounding_bounds(std::span<const float> want, const std::vector<double>& noise,
                                    double copies) {
  std::vector<double> bounds(want.size());
  for (std::size_t i = 0; i < want.size(); ++i) {
    bounds[i] = bf16_step(want[i]) + copies * noise[i];
  }
  return bounds;
}

// silu(sum_j w[c, j] x[t - width + 1 + j]) over a zero history, per token and channel. Summing
// `width` float32 products is off by at most width * eps * sum |w x|, which silu (slope below 1.1)
// carries through; exp and the division add a few eps of the result.
Expected conv_expected(std::span<const float> qkv, const DeltaNetFacts& f) {
  const auto channels = static_cast<std::size_t>(f.conv_channels());
  const auto width = static_cast<std::size_t>(f.conv_width);
  const std::size_t tokens = qkv.size() / channels;
  Expected e{std::vector<float>(qkv.size()), std::vector<double>(qkv.size())};
  for (std::size_t t = 0; t < tokens; ++t) {
    for (std::size_t c = 0; c < channels; ++c) {
      double acc = 0.0;
      double magnitude = 0.0;
      for (std::size_t j = 0; j < width; ++j) {
        if (t + j + 1 < width) {
          continue;
        }
        const double term = static_cast<double>(f.conv_weight[c * width + j]) *
                            qkv[(t + j + 1 - width) * channels + c];
        acc += term;
        magnitude += std::abs(term);
      }
      const double y = acc / (1.0 + std::exp(-acc));
      e.value[t * channels + c] = round_bf16(y);
      e.noise[t * channels + c] =
          1.1 * static_cast<double>(width) * kEps * magnitude + 4.0 * kEps * std::abs(y);
    }
  }
  return e;
}

// bf16(sigmoid(b)), and how far it may land from that: one bf16 step when the float32 sigmoid could
// fall on the other side of a rounding midpoint, otherwise nothing.
std::pair<double, double> beta_of(float b) {
  const double exact = 1.0 / (1.0 + std::exp(-static_cast<double>(b)));
  const float beta = round_bf16(exact);
  const bool may_flip = round_bf16(exact * (1.0 + 8.0 * kEps)) != beta ||
                        round_bf16(exact * (1.0 - 8.0 * kEps)) != beta;
  return {beta, may_flip ? bf16_step(beta) : 0.0};
}

struct RecurrenceExpected {
  Expected core;             // [tokens, value_heads, value_dim]
  std::vector<double> state; // [value_heads, value_dim, key_dim] after the last token
  std::vector<double> state_noise;
};

// The gated delta rule in float64 from the conv rows, a and b of one sequence, with a first-order
// bound E on how far float32 arithmetic may have moved each state element, carried step by step:
//
//   S1 = d S              E1 = d E + dd |S| + eps |S1|
//   kv = S1 . k           Ekv = E1 . |k| + |S1| . |k| (dk + K eps)
//   u  = (v - kv) beta    Eu = (Ekv + eps |v - kv|) beta + |v - kv| dbeta + eps |u|
//   S2 = S1 + u k         E2 = E1 + Eu |k| + |u| |k| (dk + eps) + eps |S2|
//   o  = S2 . q           Eo = E2 . |q| + |S2| . |q| (dq + K eps)
//
// d = exp(g) carries the float32 error of g = -exp(a_log) softplus(a + dt_bias), a few eps times
// |g|; dk and dq are the relative error of the float32 l2 normalization (a sum of K squares, a
// square root and a division) and, for q, the scale.
RecurrenceExpected recurrence_expected(std::span<const float> conv, std::span<const float> a,
                                       std::span<const float> b, const DeltaNetFacts& f) {
  const auto kh = static_cast<std::size_t>(f.key_heads);
  const auto vh = static_cast<std::size_t>(f.value_heads);
  const auto kd = static_cast<std::size_t>(f.key_dim);
  const auto vd = static_cast<std::size_t>(f.value_dim);
  const std::size_t channels = static_cast<std::size_t>(f.conv_channels());
  const std::size_t tokens = conv.size() / channels;
  const std::size_t group = vh / kh;
  const double kd_f = static_cast<double>(kd);
  const double dk = (kd_f + 4.0) * kEps;
  const double dq = (kd_f + 5.0) * kEps;
  const double scale = 1.0 / std::sqrt(kd_f);

  RecurrenceExpected r;
  r.core.value.resize(tokens * vh * vd);
  r.core.noise.resize(tokens * vh * vd);
  r.state.assign(vh * vd * kd, 0.0);
  r.state_noise.assign(vh * vd * kd, 0.0);
  std::vector<double> q(kd);
  std::vector<double> k(kd);
  auto normalize = [&](std::vector<double>& x, const float* row) {
    double sum = 0.0;
    for (std::size_t i = 0; i < kd; ++i) {
      x[i] = row[i];
      sum += x[i] * x[i];
    }
    const double norm = std::sqrt(sum + 1e-6);
    for (double& v : x) {
      v /= norm;
    }
  };
  for (std::size_t t = 0; t < tokens; ++t) {
    const float* row = conv.data() + t * channels;
    for (std::size_t hv = 0; hv < vh; ++hv) {
      const std::size_t h = hv / group;
      normalize(q, row + h * kd);
      normalize(k, row + (kh + h) * kd);
      for (double& v : q) {
        v *= scale;
      }
      const double x = static_cast<double>(a[t * vh + hv]) + f.dt_bias[hv];
      const double softplus = x <= 20.0 ? std::log1p(std::exp(x)) : x;
      const double g = -std::exp(static_cast<double>(f.a_log[hv])) * softplus;
      const double d = std::exp(g);
      const double dd = (4.0 * std::abs(g) + 4.0) * kEps * d;
      const auto [beta, dbeta] = beta_of(b[t * vh + hv]);
      const float* v_row = row + 2 * kh * kd + hv * vd;
      for (std::size_t vi = 0; vi < vd; ++vi) {
        double* s = r.state.data() + (hv * vd + vi) * kd;
        double* e = r.state_noise.data() + (hv * vd + vi) * kd;
        double kv = 0.0;
        double ekv = 0.0;
        for (std::size_t i = 0; i < kd; ++i) {
          const double s1 = d * s[i];
          e[i] = d * e[i] + dd * std::abs(s[i]) + kEps * std::abs(s1);
          s[i] = s1;
          kv += s1 * k[i];
          ekv += e[i] * std::abs(k[i]) + std::abs(s1 * k[i]) * (dk + kd_f * kEps);
        }
        const double diff = v_row[vi] - kv;
        const double u = diff * beta;
        const double eu =
            (ekv + kEps * std::abs(diff)) * beta + std::abs(diff) * dbeta + kEps * std::abs(u);
        double o = 0.0;
        double eo = 0.0;
        for (std::size_t i = 0; i < kd; ++i) {
          const double s2 = s[i] + u * k[i];
          e[i] += eu * std::abs(k[i]) + std::abs(u * k[i]) * (dk + kEps) + kEps * std::abs(s2);
          s[i] = s2;
          o += s2 * q[i];
          eo += e[i] * std::abs(q[i]) + std::abs(s2 * q[i]) * (dq + kd_f * kEps);
        }
        r.core.value[(t * vh + hv) * vd + vi] = round_bf16(o);
        r.core.noise[(t * vh + hv) * vd + vi] = eo;
      }
    }
  }
  return r;
}

// vLLM's gated norm in float64: x / rms(x) * w * silu(z) per value head, rounded once. Its float32
// arithmetic (a sum of value_dim squares, a square root, four products and silu) moves the result
// by at most (value_dim + 8) eps of itself.
Expected norm_expected(std::span<const float> core, std::span<const float> z,
                       const DeltaNetFacts& f) {
  const auto vd = static_cast<std::size_t>(f.value_dim);
  Expected e{std::vector<float>(core.size()), std::vector<double>(core.size())};
  for (std::size_t row = 0; row < core.size() / vd; ++row) {
    const float* x = core.data() + row * vd;
    double mean_square = 0.0;
    for (std::size_t i = 0; i < vd; ++i) {
      mean_square += static_cast<double>(x[i]) * x[i];
    }
    const double rstd = 1.0 / std::sqrt(mean_square / static_cast<double>(vd) + f.eps);
    for (std::size_t i = 0; i < vd; ++i) {
      const double gate = z[row * vd + i];
      const double y = x[i] * rstd * f.norm[i] * (gate / (1.0 + std::exp(-gate)));
      e.value[row * vd + i] = round_bf16(y);
      e.noise[row * vd + i] = (static_cast<double>(vd) + 8.0) * kEps * std::abs(y);
    }
  }
  return e;
}

std::vector<float> as_float(const std::vector<double>& values) {
  return {values.begin(), values.end()};
}

} // namespace

Result<DeltaNetFacts> load_deltanet_facts(const ShardedCheckpoint& checkpoint,
                                          const std::string& layer, const GatedDeltaNet& net) {
  DeltaNetFacts f;
  f.key_heads = net.key_heads;
  f.value_heads = net.value_heads;
  f.key_dim = net.key_dim;
  f.value_dim = net.value_dim;
  f.conv_width = net.conv_weight.shape()[1];
  f.eps = net.eps;
  COOKILLM_ASSIGN_OR_RETURN(f.conv_weight,
                            bf16_tensor_values(checkpoint, layer + ".conv1d.weight"));
  COOKILLM_ASSIGN_OR_RETURN(f.a_log, bf16_tensor_values(checkpoint, layer + ".A_log"));
  COOKILLM_ASSIGN_OR_RETURN(f.dt_bias, bf16_tensor_values(checkpoint, layer + ".dt_bias"));
  COOKILLM_ASSIGN_OR_RETURN(f.norm, bf16_tensor_values(checkpoint, layer + ".norm.weight"));
  COOKILLM_ASSIGN_OR_RETURN(f.out_proj_abs, abs_int4_weight(checkpoint, layer + ".out_proj"));
  return f;
}

std::vector<StageCheck> check_deltanet_chain(const DeltaNetRows& rows, const DeltaNetRefs& refs,
                                             const DeltaNetFacts& f) {
  std::vector<StageCheck> checks;
  for (const auto& [got, ref, name] :
       {std::tuple{&rows.qkv, &refs.qkv, "qkv"}, std::tuple{&rows.z, &refs.z, "z"},
        std::tuple{&rows.a, &refs.a, "a"}, std::tuple{&rows.b, &refs.b, "b"}}) {
    checks.push_back(
        {name, compare_bf16_sum(*got, first(*ref, got->size()), kLinearAbsoluteOfRms)});
  }
  const Expected conv = conv_expected(rows.qkv, f);
  checks.push_back(
      {"conv, against the conv of the chain's own qkv",
       compare_within(rows.conv, conv.value, rounding_bounds(conv.value, conv.noise, 1.0))});
  const RecurrenceExpected rec = recurrence_expected(rows.conv, rows.a, rows.b, f);
  checks.push_back({"core, against the recurrence of the chain's own conv, a and b",
                    compare_within(rows.core, rec.core.value,
                                   rounding_bounds(rec.core.value, rec.core.noise, 1.0))});
  // The float64 state rounded to float32 for the comparison adds eps of itself.
  std::vector<double> state_bounds(rec.state_noise.size());
  for (std::size_t i = 0; i < state_bounds.size(); ++i) {
    state_bounds[i] = rec.state_noise[i] + kEps * std::abs(rec.state[i]);
  }
  checks.push_back({"state after the last token, against that recurrence",
                    compare_within(rows.state, as_float(rec.state), state_bounds)});
  const Expected normed = norm_expected(rows.core, rows.z, f);
  checks.push_back({"normed, against the gated norm of the chain's own core and z",
                    compare_within(rows.normed, normed.value,
                                   rounding_bounds(normed.value, normed.noise, 1.0))});
  const std::size_t out_n = rows.out.size();
  checks.push_back(
      {"out", compare_within(
                  rows.out, first(refs.out, out_n),
                  carried_linear_bounds(first(refs.out, out_n), f.out_proj_abs, rows.normed,
                                        first(refs.normed, rows.normed.size()),
                                        static_cast<std::size_t>(f.value_heads * f.value_dim)))});
  return checks;
}

std::vector<StageCheck> check_deltanet_stateful_on_refs(const DeltaNetRows& rows,
                                                        const DeltaNetRefs& refs,
                                                        const DeltaNetFacts& f) {
  std::vector<StageCheck> checks;
  const std::size_t n = rows.conv.size();
  const Expected conv = conv_expected(first(refs.qkv, n), f);
  checks.push_back({"convolve on the reference qkv",
                    compare_within(rows.conv, first(refs.conv, n),
                                   rounding_bounds(first(refs.conv, n), conv.noise, 2.0))});
  const std::size_t heads_n = rows.core.size();
  const std::size_t gates_n = heads_n / static_cast<std::size_t>(f.value_dim);
  const RecurrenceExpected rec =
      recurrence_expected(first(refs.conv, n), first(refs.a, gates_n), first(refs.b, gates_n), f);
  checks.push_back(
      {"recur on the reference conv, a and b",
       compare_within(rows.core, first(refs.core, heads_n),
                      rounding_bounds(first(refs.core, heads_n), rec.core.noise, 2.0))});
  // The reference saves its state after its last token only.
  if (heads_n == refs.core.values.size()) {
    std::vector<double> state_bounds(rec.state_noise.size());
    for (std::size_t i = 0; i < state_bounds.size(); ++i) {
      state_bounds[i] = 2.0 * rec.state_noise[i];
    }
    checks.push_back({"state after the last token, against the reference's",
                      compare_within(rows.state, refs.state.values, state_bounds)});
  }
  const Expected normed = norm_expected(first(refs.core, heads_n), first(refs.z, heads_n), f);
  checks.push_back(
      {"norm on the reference core and z",
       compare_within(rows.normed, first(refs.normed, heads_n),
                      rounding_bounds(first(refs.normed, heads_n), normed.noise, 2.0))});
  return checks;
}

std::vector<StageCheck> check_deltanet_stateless_on_refs(const DeltaNetRows& rows,
                                                         const DeltaNetRefs& refs) {
  std::vector<StageCheck> checks;
  for (const auto& [got, ref, name] :
       {std::tuple{&rows.qkv, &refs.qkv, "project qkv from the reference x"},
        std::tuple{&rows.z, &refs.z, "project z from the reference x"},
        std::tuple{&rows.a, &refs.a, "project a from the reference x"},
        std::tuple{&rows.b, &refs.b, "project b from the reference x"},
        std::tuple{&rows.out, &refs.out, "output from the reference normed values"}}) {
    checks.push_back(
        {name, compare_bf16_sum(*got, first(*ref, got->size()), kLinearAbsoluteOfRms)});
  }
  return checks;
}

} // namespace cookillm::testing
