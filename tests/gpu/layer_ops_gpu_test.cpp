// The layer kernels on the GPU against the same references as the host tests: the int8
// embedding, the RMSNorms, the int8 lm_head, rotary embeddings and the feed-forward half of
// layer 0. Built only with
// COOKILLM_GPU_TESTS and labelled "gpu"; needs host.env and references from
// tools/ref/make_refs.sh.

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "core/half.hpp"
#include "io/checkpoint.hpp"
#include "io/model_config.hpp"
#include "kernels/elementwise.hpp"
#include "kernels/embedding.hpp"
#include "kernels/int8_linear.hpp"
#include "kernels/norm.hpp"
#include "kernels/rope.hpp"
#include "model/mlp.hpp"
#include "model/weights.hpp"
#include "support/compare.hpp"
#include "support/refs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

constexpr const char* kPrefix = "model.language_model.";

class LayerOpsGpu : public ::testing::Test {
protected:
  void SetUp() override {
    Result<std::string> dir = testing::model_dir();
    if (!dir.is_ok()) {
      GTEST_SKIP() << dir.status().message();
    }
    checkpoint_ = ShardedCheckpoint::open(dir.value()).value();
    config_ = load_model_config(dir.value()).value();
  }

  std::optional<testing::NpyF32> ref(const std::string& relative) {
    Result<testing::NpyF32> loaded = testing::load_ref(relative);
    if (!loaded.is_ok()) {
      return std::nullopt;
    }
    return std::move(loaded).value();
  }

  TensorView upload(const std::string& name) {
    return upload_tensor(backend_, arena_, *checkpoint_, name).value();
  }

  // A device copy of `values`.
  template <typename T>
  TensorView to_device(const std::vector<T>& values, DType dtype, Dims shape) {
    void* data = arena_.allocate(values.size() * sizeof(T)).value();
    EXPECT_TRUE(backend_.copy_to_device(data, values.data(), values.size() * sizeof(T)).is_ok());
    return TensorView::contiguous(data, dtype, shape, Device::kCuda).value();
  }

  TensorView device_bf16(Dims shape) {
    void* data = arena_.allocate(static_cast<std::size_t>(shape.product()) * 2).value();
    return TensorView::contiguous(data, DType::kBF16, shape, Device::kCuda).value();
  }

  // The bf16 values of a device tensor, after the queued work has run.
  std::vector<float> to_host(const TensorView& view) {
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(view.numel()));
    EXPECT_TRUE(backend_.copy_to_host(bits.data(), view.data(), bits.size() * 2).is_ok());
    EXPECT_TRUE(backend_.synchronize().is_ok());
    return testing::to_float(bits);
  }

  std::optional<ShardedCheckpoint> checkpoint_;
  ModelConfig config_;
  CudaBackend backend_ = CudaBackend::create().value();
  // The embedding table alone is 1.3 GB.
  DeviceArena arena_ = DeviceArena::create(backend_.allocator(), std::size_t{1536} << 20).value();
};

#define COOKILLM_REF_OR_SKIP(var, relative)                                                        \
  std::optional<testing::NpyF32> var = ref(relative);                                              \
  if (!var) {                                                                                      \
    GTEST_SKIP() << (relative) << " missing; run tools/ref/make_refs.sh";                          \
  }

TEST_F(LayerOpsGpu, EmbeddingMatchesCompressedTensorsExactly) {
  COOKILLM_REF_OR_SKIP(ids_ref, "embedding/embed_tokens.ids.npy");
  COOKILLM_REF_OR_SKIP(rows_ref, "embedding/embed_tokens.rows.npy");
  const std::string name = std::string(kPrefix) + "embed_tokens";
  const TensorView table = upload(name + ".weight_packed");
  const TensorView scales = upload(name + ".weight_scale");
  const std::int64_t vocab = table.shape()[0];
  const std::int64_t hidden = config_.text.hidden_size;

  // The reference ids, then two outside the table.
  std::vector<std::int32_t> ids = testing::int32_values(*ids_ref);
  ids.push_back(-1);
  ids.push_back(static_cast<std::int32_t>(vocab));
  const auto tokens = static_cast<std::int64_t>(ids.size());
  const TensorView out = device_bf16({tokens, hidden});
  const Status status =
      embed_int8(backend_, out, to_device(ids, DType::kI32, {tokens}), table, scales, 128);
  ASSERT_TRUE(status.is_ok()) << status.to_string();

  const std::vector<float> got = to_host(out);
  const std::size_t known = rows_ref->values.size();
  EXPECT_TRUE(std::equal(rows_ref->values.begin(), rows_ref->values.end(), got.begin()));
  for (std::size_t i = known; i < got.size(); ++i) {
    ASSERT_TRUE(std::isnan(got[i])) << i;
  }
}

enum class NormKind { kPlain, kGated, kAddResidual };

TEST_F(LayerOpsGpu, LmHeadMatchesTheReference) {
  COOKILLM_REF_OR_SKIP(x_ref, "lm_head/lm_head.x.npy");
  COOKILLM_REF_OR_SKIP(y_ref, "lm_head/lm_head.y.npy");
  const Int8Linear head = make_int8_linear(backend_, upload("lm_head.weight_packed"),
                                           upload("lm_head.weight_scale"), 128)
                              .value();
  // More rows than one pass of the kernel takes, so passes after the first are covered.
  const std::int64_t rows = x_ref->shape[0];
  const TensorView x =
      to_device(testing::bf16_values(*x_ref), DType::kBF16, {rows, head.in_features});
  const TensorView out = device_bf16({rows, head.out_features});
  const Status status = int8_linear(backend_, out, x, head);
  ASSERT_TRUE(status.is_ok()) << status.to_string();
  const testing::CloseStats stats =
      testing::compare_bf16_sum(to_host(out), y_ref->values, testing::kLinearAbsoluteOfRms);
  EXPECT_EQ(stats.violations, 0u) << stats.to_string();
}

struct NormCase {
  const char* layer;
  NormKind kind;
};

class NormGpu : public LayerOpsGpu, public ::testing::WithParamInterface<NormCase> {};

TEST_P(NormGpu, MatchesTheReference) {
  const std::string layer = std::string(kPrefix) + GetParam().layer;
  COOKILLM_REF_OR_SKIP(x_ref, "norms/" + layer + ".x.npy");
  COOKILLM_REF_OR_SKIP(y_ref, "norms/" + layer + ".y.npy");
  const std::int64_t rows = x_ref->shape[0];
  const std::int64_t dim = x_ref->shape[1];
  const TensorView weight = upload(layer + ".weight");
  const TensorView x = to_device(testing::bf16_values(*x_ref), DType::kBF16, {rows, dim});
  const TensorView out = device_bf16({rows, dim});
  const auto eps = static_cast<float>(config_.text.rms_norm_eps);
  Status status;
  TensorView result = out;
  switch (GetParam().kind) {
  case NormKind::kPlain:
    status = rms_norm(backend_, out, x, weight, eps);
    break;
  case NormKind::kGated: {
    COOKILLM_REF_OR_SKIP(gate_ref, "norms/" + layer + ".gate.npy");
    const TensorView gate = to_device(testing::bf16_values(*gate_ref), DType::kBF16, {rows, dim});
    status = rms_norm_gated(backend_, out, x, gate, weight, eps);
    break;
  }
  case NormKind::kAddResidual: {
    COOKILLM_REF_OR_SKIP(residual_ref, "norms/" + layer + ".residual.npy");
    COOKILLM_REF_OR_SKIP(residual_out_ref, "norms/" + layer + ".residual_out.npy");
    const TensorView residual =
        to_device(testing::bf16_values(*residual_ref), DType::kBF16, {rows, dim});
    // In place, as the model runs it.
    status = add_rms_norm(backend_, x, residual, x, weight, eps);
    ASSERT_TRUE(status.is_ok()) << status.to_string();
    // A float32 sum of two bf16 values, rounded once, has a single right answer.
    EXPECT_EQ(to_host(residual), residual_out_ref->values);
    result = x;
    break;
  }
  }
  ASSERT_TRUE(status.is_ok()) << status.to_string();
  const testing::StepStats stats = testing::compare_bf16_steps(to_host(result), y_ref->values, 1.0);
  EXPECT_EQ(stats.violations, 0u) << stats.to_string();
}

INSTANTIATE_TEST_SUITE_P(Layers, NormGpu,
                         ::testing::Values(NormCase{"layers.0.input_layernorm", NormKind::kPlain},
                                           NormCase{"layers.3.self_attn.q_norm", NormKind::kPlain},
                                           NormCase{"layers.0.linear_attn.norm", NormKind::kGated},
                                           NormCase{"layers.0.post_attention_layernorm",
                                                    NormKind::kAddResidual},
                                           NormCase{"norm", NormKind::kAddResidual}),
                         [](const ::testing::TestParamInfo<NormCase>& param_info) {
                           std::string name = param_info.param.layer;
                           for (char& c : name) {
                             c = c == '.' ? '_' : c;
                           }
                           return name;
                         });

class RopeGpu : public LayerOpsGpu, public ::testing::WithParamInterface<const char*> {};

TEST_P(RopeGpu, MatchesTransformersOnSpacedHeads) {
  const std::string prefix = std::string("rope/") + GetParam();
  COOKILLM_REF_OR_SKIP(positions_ref, prefix + ".positions.npy");
  RopeParams params;
  params.rotary_dim = config_.text.rotary_dim();
  params.theta = config_.text.rope.theta;
  for (std::size_t a = 0; a < 3 && a < config_.text.rope.mrope_section.size(); ++a) {
    params.mrope_section[a] = config_.text.rope.mrope_section[a];
  }
  const RopeTable table = make_rope_table(params).value();
  const std::int64_t tokens = positions_ref->shape[0];
  const TensorView positions =
      to_device(testing::int32_values(*positions_ref), DType::kI32, {tokens, 3});

  for (const char* tensor : {"q", "k"}) {
    COOKILLM_REF_OR_SKIP(in_ref, prefix + "." + tensor + ".npy");
    COOKILLM_REF_OR_SKIP(out_ref, prefix + "." + tensor + "_out.npy");
    const std::int64_t heads = in_ref->shape[1];
    const std::int64_t dim = in_ref->shape[2];
    // Each head followed by a head's worth of other values, as in a projection that interleaves
    // heads with something else. The other values must come through untouched.
    std::vector<std::uint16_t> wide(static_cast<std::size_t>(tokens * heads * 2 * dim),
                                    float_to_bf16_bits(7.0f));
    const std::vector<std::uint16_t> values = testing::bf16_values(*in_ref);
    for (std::int64_t r = 0; r < tokens * heads; ++r) {
      std::copy_n(values.begin() + r * dim, dim, wide.begin() + r * 2 * dim);
    }
    const TensorView buffer = to_device(wide, DType::kBF16, {tokens, heads, 2 * dim});
    const TensorView x = TensorView::strided(buffer.data(), DType::kBF16, {tokens, heads, dim},
                                             {heads * 2 * dim, 2 * dim, 1}, Device::kCuda)
                             .value();
    const Status status = apply_rope(backend_, x, positions, table);
    ASSERT_TRUE(status.is_ok()) << status.to_string();

    const std::vector<float> all = to_host(buffer);
    std::vector<float> got;
    for (std::int64_t r = 0; r < tokens * heads; ++r) {
      got.insert(got.end(), all.begin() + r * 2 * dim, all.begin() + r * 2 * dim + dim);
      for (std::int64_t i = dim; i < 2 * dim; ++i) {
        ASSERT_EQ(all[static_cast<std::size_t>(r * 2 * dim + i)], 7.0f) << tensor << " row " << r;
      }
    }
    const testing::CloseStats stats = testing::compare_close(
        got, out_ref->values, testing::kLinearRelative, testing::kLinearAbsoluteOfRms);
    EXPECT_EQ(stats.violations, 0u) << tensor << ": " << stats.to_string();
  }
}

INSTANTIATE_TEST_SUITE_P(Cases, RopeGpu, ::testing::Values("text", "grid"),
                         [](const ::testing::TestParamInfo<const char*>& param_info) {
                           return std::string(param_info.param);
                         });

TEST_F(LayerOpsGpu, FeedForwardBlockMatchesTheReference) {
  const std::string layer = std::string(kPrefix) + "layers.0";
  COOKILLM_REF_OR_SKIP(x_ref, "ffn_block/" + layer + ".ffn.x.npy");
  COOKILLM_REF_OR_SKIP(h_ref, "ffn_block/" + layer + ".ffn.h.npy");
  COOKILLM_REF_OR_SKIP(down_ref, "ffn_block/" + layer + ".ffn.down.npy");
  COOKILLM_REF_OR_SKIP(out_ref, "ffn_block/" + layer + ".ffn.out.npy");
  const std::int64_t rows = x_ref->shape[0];
  const std::int64_t hidden = x_ref->shape[1];

  DeviceArena staging = DeviceArena::create(backend_.allocator(), std::size_t{64} << 20).value();
  DeviceArena scratch = DeviceArena::create(backend_.allocator(), std::size_t{64} << 20).value();
  const Mlp mlp = load_mlp(backend_, arena_, staging, *checkpoint_, layer + ".mlp").value();
  const TensorView norm_weight = upload(layer + ".post_attention_layernorm.weight");

  const TensorView x = to_device(testing::bf16_values(*x_ref), DType::kBF16, {rows, hidden});
  const TensorView h = device_bf16({rows, hidden});
  const TensorView down = device_bf16({rows, hidden});
  const TensorView out = device_bf16({rows, hidden});
  ASSERT_TRUE(
      rms_norm(backend_, h, x, norm_weight, static_cast<float>(config_.text.rms_norm_eps)).is_ok());
  ASSERT_TRUE(mlp_forward(backend_, down, h, mlp, scratch).is_ok());
  ASSERT_TRUE(add(backend_, out, x, down).is_ok());
  EXPECT_EQ(scratch.used(), 0u);

  // Each stage with the measure that fits it, as in the host test.
  const testing::StepStats h_stats = testing::compare_bf16_steps(to_host(h), h_ref->values, 1.0);
  EXPECT_EQ(h_stats.violations, 0u) << "norm: " << h_stats.to_string();
  const testing::CloseStats down_stats =
      testing::compare_bf16_sum(to_host(down), down_ref->values, testing::kLinearAbsoluteOfRms);
  EXPECT_EQ(down_stats.violations, 0u) << "mlp: " << down_stats.to_string();
  const testing::CloseStats out_stats = testing::compare_residual_sum(
      to_host(out), out_ref->values, down_ref->values, testing::kLinearAbsoluteOfRms);
  EXPECT_EQ(out_stats.violations, 0u) << "out: " << out_stats.to_string();
}

} // namespace
} // namespace cookillm
