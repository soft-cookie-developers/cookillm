#include "support/attention_bounds.hpp"

#include "core/half.hpp"
#include "core/host_backend.hpp"
#include "kernels/dequant.hpp"
#include "support/checkpoint_view.hpp"
#include "support/refs.hpp"

#include <algorithm>
#include <cmath>
#include <span>

namespace cookillm::testing {
namespace {

double rms(std::span<const float> values) {
  double sum = 0.0;
  for (const float v : values) {
    sum += static_cast<double>(v) * v;
  }
  return values.empty() ? 0.0 : std::sqrt(sum / static_cast<double>(values.size()));
}

float round_bf16(double value) {
  return bf16_bits_to_float(float_to_bf16_bits(static_cast<float>(value)));
}

// bf16(sigmoid(gate)), as the model code rounds it before the product.
double gate_sigmoid(float gate) {
  return round_bf16(1.0 / (1.0 + std::exp(-static_cast<double>(gate))));
}

std::span<const float> first(const NpyF32& ref, std::size_t count) {
  return std::span(ref.values).first(count);
}

Result<std::vector<float>> bf16_tensor(const ShardedCheckpoint& checkpoint,
                                       const std::string& name) {
  TensorView view;
  COOKILLM_ASSIGN_OR_RETURN(view, mapped_tensor(checkpoint, name));
  if (view.dtype() != DType::kBF16) {
    return Status(StatusCode::kInvalidArgument, name + " is not BF16");
  }
  const auto* bits = static_cast<const std::uint16_t*>(view.data());
  return to_float(std::span(bits, static_cast<std::size_t>(view.numel())));
}

// Bounds on q or k after norm and RoPE, rows [tokens, heads] of head_dim. The raw projection is
// within one step plus the linear slack. The norm scales that by |1 + w| / rms, the rms itself
// moves by at most the projection's error weighted by the values (to first order), and the norm
// rounds once. RoPE mixes each pair with |cos| and |sin| at position t, the same on every mrope
// axis, and rounds once more; the dims past the rotary ones pass through unchanged.
std::vector<double> projected_bounds(std::span<const float> raw, std::span<const float> after,
                                     std::span<const float> weight, double eps,
                                     const RopeTable& rope, std::int64_t heads,
                                     std::int64_t head_dim) {
  const auto d = static_cast<std::size_t>(head_dim);
  const auto pairs = static_cast<std::size_t>(rope.pairs);
  const double raw_slack = kLinearAbsoluteOfRms * rms(raw);
  std::vector<double> bounds(after.size());
  std::vector<double> normed(d);
  for (std::size_t row = 0; row < after.size() / d; ++row) {
    const float* x = raw.data() + row * d;
    double mean_square = 0.0;
    for (std::size_t i = 0; i < d; ++i) {
      mean_square += static_cast<double>(x[i]) * x[i];
    }
    mean_square = mean_square / static_cast<double>(d) + eps;
    const double inv = 1.0 / std::sqrt(mean_square);
    double inv_shift = 0.0;
    for (std::size_t i = 0; i < d; ++i) {
      inv_shift += std::abs(x[i]) * (bf16_step(x[i]) + raw_slack);
    }
    inv_shift /= static_cast<double>(d) * mean_square;
    for (std::size_t i = 0; i < d; ++i) {
      const double scale = std::abs(1.0 + weight[i]) * inv;
      normed[i] = scale * (bf16_step(x[i]) + raw_slack + std::abs(x[i]) * inv_shift) +
                  bf16_step(static_cast<float>(x[i] * (1.0 + weight[i]) * inv));
    }
    const auto position = static_cast<double>(row / static_cast<std::size_t>(heads));
    double* out = bounds.data() + row * d;
    for (std::size_t j = 0; j < pairs; ++j) {
      const double angle = position * rope.inv_freq[j];
      const double c = std::abs(std::cos(angle));
      const double s = std::abs(std::sin(angle));
      out[j] = c * normed[j] + s * normed[j + pairs];
      out[j + pairs] = c * normed[j + pairs] + s * normed[j];
    }
    for (std::size_t i = 2 * pairs; i < d; ++i) {
      out[i] = normed[i];
    }
    for (std::size_t i = 0; i < d; ++i) {
      out[i] += bf16_step(after[row * d + i]);
    }
  }
  return bounds;
}

// What the model code computes from q, gate, k and v of one sequence, causal, in float64 with
// its rounding points: attn = bf16(softmax(q k / sqrt(d)) v), gated = bf16(attn * bf16(sigmoid)).
struct Attended {
  std::vector<float> attn;
  std::vector<float> gated;
};

Attended attend_reference(std::span<const float> q, std::span<const float> gate,
                          std::span<const float> k, std::span<const float> v,
                          const AttentionLayerFacts& facts) {
  const auto d = static_cast<std::size_t>(facts.head_dim);
  const auto heads = static_cast<std::size_t>(facts.heads);
  const auto kv_heads = static_cast<std::size_t>(facts.kv_heads);
  const std::size_t tokens = q.size() / (heads * d);
  const double scale = 1.0 / std::sqrt(static_cast<double>(d));
  Attended result{std::vector<float>(q.size()), std::vector<float>(q.size())};
  std::vector<double> weights(tokens);
  for (std::size_t t = 0; t < tokens; ++t) {
    for (std::size_t h = 0; h < heads; ++h) {
      const std::size_t kv = h / (heads / kv_heads);
      const float* qr = q.data() + (t * heads + h) * d;
      double top = -INFINITY;
      for (std::size_t j = 0; j <= t; ++j) {
        const float* kr = k.data() + (j * kv_heads + kv) * d;
        double dot = 0.0;
        for (std::size_t i = 0; i < d; ++i) {
          dot += static_cast<double>(qr[i]) * kr[i];
        }
        weights[j] = dot * scale;
        top = std::max(top, weights[j]);
      }
      double total = 0.0;
      for (std::size_t j = 0; j <= t; ++j) {
        weights[j] = std::exp(weights[j] - top);
        total += weights[j];
      }
      for (std::size_t i = 0; i < d; ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j <= t; ++j) {
          sum += weights[j] * v[(j * kv_heads + kv) * d + i];
        }
        const std::size_t at = (t * heads + h) * d + i;
        result.attn[at] = round_bf16(sum / total);
        result.gated[at] =
            round_bf16(static_cast<double>(result.attn[at]) * gate_sigmoid(gate[at]));
      }
    }
  }
  return result;
}

// Bounds on gated, which attend rounds twice: attention to bf16, then the product with the gate.
// An attention value on a rounding tie can land either side, a step that the gate scales and that
// may sit in a larger binade than the product's. So: one step of gated, plus bf16(sigmoid(gate))
// times one step of attention plus the slack of its sum.
std::vector<double> attend_bounds(std::span<const float> gated, std::span<const float> attn,
                                  std::span<const float> gate) {
  const double attn_slack = kLinearAbsoluteOfRms * rms(attn);
  std::vector<double> bounds(gated.size());
  for (std::size_t i = 0; i < gated.size(); ++i) {
    bounds[i] = bf16_step(gated[i]) + gate_sigmoid(gate[i]) * (bf16_step(attn[i]) + attn_slack);
  }
  return bounds;
}

// One step plus the linear slack for each output, plus sum_i |W[j][i]| |in_got[i] - in_want[i]|
// over the inputs that differ, row by row of [tokens, in].
std::vector<double> carried_linear_bounds(std::span<const float> want, std::span<const float> w_abs,
                                          std::span<const float> in_got,
                                          std::span<const float> in_want, std::size_t inputs) {
  const std::size_t tokens = in_want.size() / inputs;
  const std::size_t outputs = want.size() / tokens;
  const double slack = kLinearAbsoluteOfRms * rms(want);
  std::vector<double> bounds(want.size());
  for (std::size_t t = 0; t < tokens; ++t) {
    double* row = bounds.data() + t * outputs;
    for (std::size_t j = 0; j < outputs; ++j) {
      row[j] = bf16_step(want[t * outputs + j]) + slack;
    }
    for (std::size_t i = 0; i < inputs; ++i) {
      const double delta =
          std::abs(static_cast<double>(in_got[t * inputs + i]) - in_want[t * inputs + i]);
      if (delta == 0.0) {
        continue;
      }
      for (std::size_t j = 0; j < outputs; ++j) {
        row[j] += delta * w_abs[j * inputs + i];
      }
    }
  }
  return bounds;
}

} // namespace

Result<AttentionLayerFacts> load_attention_facts(const ShardedCheckpoint& checkpoint,
                                                 const std::string& layer,
                                                 const FullAttention& attention) {
  AttentionLayerFacts facts;
  facts.heads = attention.heads;
  facts.kv_heads = attention.kv_heads;
  facts.head_dim = attention.head_dim;
  facts.eps = attention.eps;
  facts.rope = attention.rope;
  COOKILLM_ASSIGN_OR_RETURN(facts.q_norm, bf16_tensor(checkpoint, layer + ".q_norm.weight"));
  COOKILLM_ASSIGN_OR_RETURN(facts.k_norm, bf16_tensor(checkpoint, layer + ".k_norm.weight"));

  HostBackend backend;
  TensorView packed;
  COOKILLM_ASSIGN_OR_RETURN(packed, mapped_tensor(checkpoint, layer + ".o_proj.weight_packed"));
  TensorView scales;
  COOKILLM_ASSIGN_OR_RETURN(scales, mapped_tensor(checkpoint, layer + ".o_proj.weight_scale"));
  const Dims shape({attention.o_proj.out_features, attention.o_proj.in_features});
  facts.o_proj_abs.resize(static_cast<std::size_t>(shape.product()));
  TensorView out;
  COOKILLM_ASSIGN_OR_RETURN(
      out, TensorView::contiguous(facts.o_proj_abs.data(), DType::kF32, shape, Device::kHost));
  COOKILLM_RETURN_IF_ERROR(dequantize_int4(backend, out, packed, scales, 128));
  for (float& w : facts.o_proj_abs) {
    w = std::abs(w);
  }
  return facts;
}

std::vector<StageCheck> check_chain(const AttentionRows& rows, const AttentionRefs& refs,
                                    const AttentionLayerFacts& f) {
  const std::size_t n = rows.q.size();
  const std::size_t kv_n = rows.k.size();
  std::vector<StageCheck> checks;
  checks.push_back({"v", compare_bf16_sum(rows.v, first(refs.v, kv_n), kLinearAbsoluteOfRms)});
  checks.push_back(
      {"gate", compare_bf16_sum(rows.gate, first(refs.gate, n), kLinearAbsoluteOfRms)});
  const std::vector<double> q_bounds = projected_bounds(
      first(refs.q_raw, n), first(refs.q, n), f.q_norm, f.eps, f.rope, f.heads, f.head_dim);
  checks.push_back({"q", compare_within(rows.q, first(refs.q, n), q_bounds)});
  const std::vector<double> k_bounds =
      projected_bounds(first(refs.k_raw, kv_n), first(refs.k, kv_n), f.k_norm, f.eps, f.rope,
                       f.kv_heads, f.head_dim);
  checks.push_back({"k", compare_within(rows.k, first(refs.k, kv_n), k_bounds)});

  const Attended attended = attend_reference(rows.q, rows.gate, rows.k, rows.v, f);
  checks.push_back({"gated, against attention of the chain's own inputs",
                    compare_within(rows.gated, attended.gated,
                                   attend_bounds(attended.gated, attended.attn, rows.gate))});

  const std::size_t out_n = rows.out.size();
  const std::vector<double> out_bounds =
      carried_linear_bounds(first(refs.out, out_n), f.o_proj_abs, rows.gated, first(refs.gated, n),
                            static_cast<std::size_t>(f.heads * f.head_dim));
  checks.push_back({"out", compare_within(rows.out, first(refs.out, out_n), out_bounds)});
  return checks;
}

std::vector<StageCheck> check_stages_on_refs(const AttentionRows& rows, const AttentionRefs& refs) {
  const std::size_t n = rows.gated.size();
  return {
      {"attend on the reference's q, gate, k, v",
       compare_within(
           rows.gated, first(refs.gated, n),
           attend_bounds(first(refs.gated, n), first(refs.attn, n), first(refs.gate, n)))},
      {"output on the reference's gated values",
       compare_bf16_sum(rows.out, first(refs.out, rows.out.size()), kLinearAbsoluteOfRms)},
  };
}

} // namespace cookillm::testing
