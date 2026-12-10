// The layer kernels on the host against references from the model code (transformers,
// compressed-tensors, and vLLM for the gated and the fused add norms) on real tensors of the
// checkpoint: the int8 embedding, the RMSNorms, the int8 lm_head, rotary embeddings and the
// feed-forward half of layer 0. Needs
// COOKILLM_MODEL_DIR and COOKILLM_REF_DIR in host.env and references from tools/ref/make_refs.sh;
// skipped otherwise.

#include "core/device_arena.hpp"
#include "core/host_backend.hpp"
#include "io/checkpoint.hpp"
#include "io/model_config.hpp"
#include "kernels/elementwise.hpp"
#include "kernels/embedding.hpp"
#include "kernels/int8_linear.hpp"
#include "kernels/norm.hpp"
#include "kernels/rope.hpp"
#include "model/mlp.hpp"
#include "support/checkpoint_view.hpp"
#include "support/compare.hpp"
#include "support/refs.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

constexpr const char* kPrefix = "model.language_model.";

TensorView host_view(void* data, DType dtype, Dims shape) {
  return TensorView::contiguous(data, dtype, shape, Device::kHost).value();
}

class LayerOpsReference : public ::testing::Test {
protected:
  void SetUp() override {
    Result<std::string> dir = testing::model_dir();
    if (!dir.is_ok()) {
      GTEST_SKIP() << dir.status().message();
    }
    checkpoint_ = ShardedCheckpoint::open(dir.value()).value();
    config_ = load_model_config(dir.value()).value();
  }

  // The reference `relative`, or a skip.
  std::optional<testing::NpyF32> ref(const std::string& relative) {
    Result<testing::NpyF32> loaded = testing::load_ref(relative);
    if (!loaded.is_ok()) {
      return std::nullopt;
    }
    return std::move(loaded).value();
  }

  std::optional<ShardedCheckpoint> checkpoint_;
  ModelConfig config_;
  HostBackend backend_;
};

#define COOKILLM_REF_OR_SKIP(var, relative)                                                        \
  std::optional<testing::NpyF32> var = ref(relative);                                              \
  if (!var) {                                                                                      \
    GTEST_SKIP() << (relative) << " missing; run tools/ref/make_refs.sh";                          \
  }

TEST_F(LayerOpsReference, EmbeddingMatchesCompressedTensorsExactly) {
  COOKILLM_REF_OR_SKIP(ids_ref, "embedding/embed_tokens.ids.npy");
  COOKILLM_REF_OR_SKIP(rows_ref, "embedding/embed_tokens.rows.npy");
  const std::string name = std::string(kPrefix) + "embed_tokens";
  const TensorView table = testing::mapped_tensor(*checkpoint_, name + ".weight_packed").value();
  const TensorView scales = testing::mapped_tensor(*checkpoint_, name + ".weight_scale").value();
  std::vector<std::int32_t> ids = testing::int32_values(*ids_ref);
  const auto tokens = static_cast<std::int64_t>(ids.size());
  const std::int64_t hidden = config_.text.hidden_size;
  std::vector<std::uint16_t> out(static_cast<std::size_t>(tokens * hidden));
  const Status status =
      embed_int8(backend_, host_view(out.data(), DType::kBF16, {tokens, hidden}),
                 host_view(ids.data(), DType::kI32, {tokens}), table, scales, 128);
  ASSERT_TRUE(status.is_ok()) << status.to_string();
  EXPECT_EQ(testing::to_float(out), rows_ref->values);
}

enum class NormKind { kPlain, kGated, kAddResidual };

struct NormCase {
  const char* layer;
  NormKind kind;
};

class NormReference : public LayerOpsReference, public ::testing::WithParamInterface<NormCase> {};

TEST_P(NormReference, MatchesTheReference) {
  const std::string layer = std::string(kPrefix) + GetParam().layer;
  COOKILLM_REF_OR_SKIP(x_ref, "norms/" + layer + ".x.npy");
  COOKILLM_REF_OR_SKIP(y_ref, "norms/" + layer + ".y.npy");
  const TensorView weight = testing::mapped_tensor(*checkpoint_, layer + ".weight").value();
  const std::int64_t rows = x_ref->shape[0];
  const std::int64_t dim = x_ref->shape[1];
  std::vector<std::uint16_t> x = testing::bf16_values(*x_ref);
  std::vector<std::uint16_t> out(x.size());
  const TensorView out_view = host_view(out.data(), DType::kBF16, {rows, dim});
  const TensorView x_view = host_view(x.data(), DType::kBF16, {rows, dim});
  const auto eps = static_cast<float>(config_.text.rms_norm_eps);
  Status status;
  const std::vector<std::uint16_t>* result = &out;
  switch (GetParam().kind) {
  case NormKind::kPlain:
    status = rms_norm(backend_, out_view, x_view, weight, eps);
    break;
  case NormKind::kGated: {
    COOKILLM_REF_OR_SKIP(gate_ref, "norms/" + layer + ".gate.npy");
    std::vector<std::uint16_t> gate = testing::bf16_values(*gate_ref);
    status = rms_norm_gated(backend_, out_view, x_view,
                            host_view(gate.data(), DType::kBF16, {rows, dim}), weight, eps);
    break;
  }
  case NormKind::kAddResidual: {
    COOKILLM_REF_OR_SKIP(residual_ref, "norms/" + layer + ".residual.npy");
    COOKILLM_REF_OR_SKIP(residual_out_ref, "norms/" + layer + ".residual_out.npy");
    std::vector<std::uint16_t> residual = testing::bf16_values(*residual_ref);
    // In place, as the model runs it.
    status = add_rms_norm(backend_, x_view, host_view(residual.data(), DType::kBF16, {rows, dim}),
                          x_view, weight, eps);
    ASSERT_TRUE(status.is_ok()) << status.to_string();
    // A float32 sum of two bf16 values, rounded once, has a single right answer.
    EXPECT_EQ(testing::to_float(residual), residual_out_ref->values);
    result = &x;
    break;
  }
  }
  ASSERT_TRUE(status.is_ok()) << status.to_string();
  const testing::StepStats stats =
      testing::compare_bf16_steps(testing::to_float(*result), y_ref->values, 1.0);
  EXPECT_EQ(stats.violations, 0u) << stats.to_string();
}

INSTANTIATE_TEST_SUITE_P(Layers, NormReference,
                         ::testing::Values(NormCase{"layers.0.input_layernorm", NormKind::kPlain},
                                           NormCase{"layers.3.self_attn.q_norm", NormKind::kPlain},
                                           NormCase{"layers.0.linear_attn.norm", NormKind::kGated},
                                           NormCase{"layers.0.post_attention_layernorm",
                                                    NormKind::kAddResidual},
                                           NormCase{"norm", NormKind::kAddResidual}));

TEST_F(LayerOpsReference, LmHeadMatchesTheReference) {
  COOKILLM_REF_OR_SKIP(x_ref, "lm_head/lm_head.x.npy");
  COOKILLM_REF_OR_SKIP(y_ref, "lm_head/lm_head.y.npy");
  const TensorView weight = testing::mapped_tensor(*checkpoint_, "lm_head.weight_packed").value();
  const TensorView scales = testing::mapped_tensor(*checkpoint_, "lm_head.weight_scale").value();
  const Int8Linear head = make_int8_linear(backend_, weight, scales, 128).value();
  const std::int64_t rows = x_ref->shape[0];
  std::vector<std::uint16_t> x = testing::bf16_values(*x_ref);
  std::vector<std::uint16_t> out(static_cast<std::size_t>(rows * head.out_features));
  const Status status =
      int8_linear(backend_, host_view(out.data(), DType::kBF16, {rows, head.out_features}),
                  host_view(x.data(), DType::kBF16, {rows, head.in_features}), head);
  ASSERT_TRUE(status.is_ok()) << status.to_string();
  const testing::CloseStats stats = testing::compare_bf16_sum(testing::to_float(out), y_ref->values,
                                                              testing::kLinearAbsoluteOfRms);
  EXPECT_EQ(stats.violations, 0u) << stats.to_string();
}

RopeTable checkpoint_rope_table(const ModelConfig& config) {
  RopeParams params;
  params.rotary_dim = config.text.rotary_dim();
  params.theta = config.text.rope.theta;
  for (std::size_t a = 0; a < 3 && a < config.text.rope.mrope_section.size(); ++a) {
    params.mrope_section[a] = config.text.rope.mrope_section[a];
  }
  return make_rope_table(params).value();
}

TEST_F(LayerOpsReference, RopeFrequenciesMatchTransformersExactly) {
  COOKILLM_REF_OR_SKIP(inv_freq, "rope/inv_freq.npy");
  const RopeTable table = checkpoint_rope_table(config_);
  ASSERT_EQ(static_cast<std::size_t>(table.pairs), inv_freq->values.size());
  for (int j = 0; j < table.pairs; ++j) {
    EXPECT_EQ(table.inv_freq[static_cast<std::size_t>(j)],
              inv_freq->values[static_cast<std::size_t>(j)])
        << j;
  }
}

class RopeReference : public LayerOpsReference,
                      public ::testing::WithParamInterface<const char*> {};

TEST_P(RopeReference, MatchesTransformers) {
  const std::string prefix = std::string("rope/") + GetParam();
  COOKILLM_REF_OR_SKIP(positions_ref, prefix + ".positions.npy");
  const RopeTable table = checkpoint_rope_table(config_);
  std::vector<std::int32_t> positions = testing::int32_values(*positions_ref);
  const std::int64_t tokens = positions_ref->shape[0];
  for (const char* tensor : {"q", "k"}) {
    COOKILLM_REF_OR_SKIP(in_ref, prefix + "." + tensor + ".npy");
    COOKILLM_REF_OR_SKIP(out_ref, prefix + "." + tensor + "_out.npy");
    std::vector<std::uint16_t> x = testing::bf16_values(*in_ref);
    const Status status = apply_rope(
        backend_, host_view(x.data(), DType::kBF16, {tokens, in_ref->shape[1], in_ref->shape[2]}),
        host_view(positions.data(), DType::kI32, {tokens, 3}), table);
    ASSERT_TRUE(status.is_ok()) << status.to_string();
    const testing::CloseStats stats =
        testing::compare_close(testing::to_float(x), out_ref->values, testing::kLinearRelative,
                               testing::kLinearAbsoluteOfRms);
    EXPECT_EQ(stats.violations, 0u) << tensor << ": " << stats.to_string();
  }
}

INSTANTIATE_TEST_SUITE_P(Cases, RopeReference, ::testing::Values("text", "grid"));

TEST_F(LayerOpsReference, FeedForwardBlockMatchesTheReference) {
  const std::string layer = std::string(kPrefix) + "layers.0";
  COOKILLM_REF_OR_SKIP(x_ref, "ffn_block/" + layer + ".ffn.x.npy");
  COOKILLM_REF_OR_SKIP(h_ref, "ffn_block/" + layer + ".ffn.h.npy");
  COOKILLM_REF_OR_SKIP(down_ref, "ffn_block/" + layer + ".ffn.down.npy");
  COOKILLM_REF_OR_SKIP(out_ref, "ffn_block/" + layer + ".ffn.out.npy");
  // Two rows keep the host matmuls short; the GPU test covers all of them.
  constexpr std::int64_t kRows = 2;
  const std::int64_t hidden = x_ref->shape[1];

  DeviceArena weights = DeviceArena::create(backend_.allocator(), std::size_t{160} << 20).value();
  DeviceArena staging = DeviceArena::create(backend_.allocator(), std::size_t{64} << 20).value();
  DeviceArena scratch = DeviceArena::create(backend_.allocator(), std::size_t{16} << 20).value();
  const Mlp mlp = load_mlp(backend_, weights, staging, *checkpoint_, layer + ".mlp").value();
  const TensorView norm_weight =
      testing::mapped_tensor(*checkpoint_, layer + ".post_attention_layernorm.weight").value();

  std::vector<std::uint16_t> x = testing::bf16_rows(*x_ref, kRows);
  std::vector<std::uint16_t> h(x.size());
  std::vector<std::uint16_t> down(x.size());
  std::vector<std::uint16_t> out(x.size());
  const TensorView x_view = host_view(x.data(), DType::kBF16, {kRows, hidden});
  const TensorView h_view = host_view(h.data(), DType::kBF16, {kRows, hidden});
  const TensorView down_view = host_view(down.data(), DType::kBF16, {kRows, hidden});
  const TensorView out_view = host_view(out.data(), DType::kBF16, {kRows, hidden});
  ASSERT_TRUE(
      rms_norm(backend_, h_view, x_view, norm_weight, static_cast<float>(config_.text.rms_norm_eps))
          .is_ok());
  ASSERT_TRUE(mlp_forward(backend_, down_view, h_view, mlp, scratch).is_ok());
  ASSERT_TRUE(add(backend_, out_view, x_view, down_view).is_ok());
  EXPECT_EQ(scratch.used(), 0u);

  // Each stage with the measure that fits it: the norm and the sum are one rounding of float32
  // math, checked in bf16 steps; the MLP output is a sum over 17408 products, checked against the
  // scale of its row as the int4_linear tests are, and the residual sum carries that error.
  const std::size_t count = x.size();
  const auto first = [count](const testing::NpyF32& ref) {
    return std::span(ref.values).first(count);
  };
  const testing::StepStats h_stats =
      testing::compare_bf16_steps(testing::to_float(h), first(*h_ref), 1.0);
  EXPECT_EQ(h_stats.violations, 0u) << "norm: " << h_stats.to_string();
  const testing::CloseStats down_stats = testing::compare_bf16_sum(
      testing::to_float(down), first(*down_ref), testing::kLinearAbsoluteOfRms);
  EXPECT_EQ(down_stats.violations, 0u) << "mlp: " << down_stats.to_string();
  const testing::CloseStats out_stats = testing::compare_residual_sum(
      testing::to_float(out), first(*out_ref), first(*down_ref), testing::kLinearAbsoluteOfRms);
  EXPECT_EQ(out_stats.violations, 0u) << "out: " << out_stats.to_string();
}

} // namespace
} // namespace cookillm
