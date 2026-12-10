// The full attention layer on the host against the reference from the model code, on layer 3 of
// the checkpoint, decoding all 40 reference tokens one at a time through a paged cache with
// scrambled blocks. Each stage is checked on its own: fed the reference's inputs, and in the chain
// with the error its inputs carry. Needs host.env and references from tools/ref/make_refs.sh;
// skipped otherwise.

#include "core/device_arena.hpp"
#include "core/host_backend.hpp"
#include "io/checkpoint.hpp"
#include "io/model_config.hpp"
#include "model/full_attention.hpp"
#include "support/attention_bounds.hpp"
#include "support/attention_run.hpp"
#include "support/refs.hpp"

#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

constexpr const char* kLayer = "model.language_model.layers.3.self_attn";
// Blocks of 3 spread the 40 tokens over 14 scrambled blocks.
constexpr int kBlockSize = 3;

struct Layer {
  // The int4 projections are dequantized once, since every test multiplies with them many times.
  HostBackend backend{HostBackendOptions{.dequantize_int4 = true}};
  // Layer 3's attention takes 200 MiB with its int4 weights dequantized to bf16.
  DeviceArena weights = DeviceArena::create(backend.allocator(), std::size_t{256} << 20).value();
  DeviceArena staging = DeviceArena::create(backend.allocator(), std::size_t{48} << 20).value();
  DeviceArena scratch = DeviceArena::create(backend.allocator(), std::size_t{8} << 20).value();
  std::optional<ShardedCheckpoint> checkpoint;
  std::optional<FullAttention> attention;
  testing::AttentionRefs refs;
  testing::AttentionLayerFacts facts;
};

class FullAttentionReference : public ::testing::Test {
protected:
  // Loading the layer and |o_proj| once serves every test.
  static void SetUpTestSuite() {
    Result<std::string> dir = testing::model_dir();
    Result<testing::AttentionRefs> refs = testing::load_attention_refs(kLayer);
    if (!dir.is_ok() || !refs.is_ok()) {
      skip_reason_ = new std::string((dir.is_ok() ? refs.status() : dir.status()).message());
      return;
    }
    layer_ = new Layer;
    layer_->refs = std::move(refs).value();
    layer_->checkpoint = ShardedCheckpoint::open(dir.value()).value();
    const ModelConfig config = load_model_config(dir.value()).value();
    layer_->attention = load_full_attention(layer_->backend, layer_->weights, layer_->staging,
                                            *layer_->checkpoint, kLayer, config.text)
                            .value();
    layer_->facts =
        testing::load_attention_facts(*layer_->checkpoint, kLayer, *layer_->attention).value();
  }

  static void TearDownTestSuite() {
    delete layer_;
    layer_ = nullptr;
    delete skip_reason_;
    skip_reason_ = nullptr;
  }

  void SetUp() override {
    if (skip_reason_ != nullptr) {
      GTEST_SKIP() << *skip_reason_;
    }
  }

  // A fresh cache for one sequence of every reference token, and the schedule decoding `tokens`
  // of them one at a time.
  testing::DecodePlan plan() const {
    return {1, (layer_->refs.tokens() + kBlockSize - 1) / kBlockSize, kBlockSize};
  }
  KvCacheLayer fresh_cache(const testing::DecodePlan& p) const {
    return create_kv_cache_layer(layer_->backend, layer_->weights, *layer_->attention, p.blocks(),
                                 kBlockSize)
        .value();
  }
  static testing::DecodeSteps one_at_a_time(int tokens) {
    testing::DecodeSteps steps;
    for (int t = 0; t < tokens; ++t) {
      steps.push_back({{0, t}});
    }
    return steps;
  }

  static Layer* layer_;
  static std::string* skip_reason_;
};

Layer* FullAttentionReference::layer_ = nullptr;
std::string* FullAttentionReference::skip_reason_ = nullptr;

TEST_F(FullAttentionReference, ChainedStagesStayWithinWhatTheirInputsCarry) {
  Layer& l = *layer_;
  const testing::DecodePlan p = plan();
  const auto rows =
      testing::run_attention_chain(l.backend, *l.attention, fresh_cache(p), p,
                                   one_at_a_time(l.refs.tokens()), l.refs, 1, l.scratch);
  ASSERT_TRUE(rows.is_ok()) << rows.status().to_string();
  EXPECT_EQ(l.scratch.used(), 0u);
  for (const testing::StageCheck& check : testing::check_chain(rows.value()[0], l.refs, l.facts)) {
    EXPECT_EQ(check.stats.violations, 0u) << check.stage << ": " << check.stats.to_string();
  }
}

TEST_F(FullAttentionReference, StagesOnReferenceInputsMatchTheReference) {
  Layer& l = *layer_;
  const testing::DecodePlan p = plan();
  const auto rows =
      testing::run_attention_stages_on_refs(l.backend, *l.attention, fresh_cache(p), p,
                                            one_at_a_time(l.refs.tokens()), l.refs, 1, l.scratch);
  ASSERT_TRUE(rows.is_ok()) << rows.status().to_string();
  for (const testing::StageCheck& check : testing::check_stages_on_refs(rows.value()[0], l.refs)) {
    EXPECT_EQ(check.stats.violations, 0u) << check.stage << ": " << check.stats.to_string();
  }
}

TEST_F(FullAttentionReference, DecodeIsTheChainOfItsStages) {
  Layer& l = *layer_;
  // A few tokens are enough: the two differ only in who calls the stages.
  constexpr int kTokens = 4;
  const testing::DecodePlan p = plan();
  const auto chained = testing::run_attention_chain(l.backend, *l.attention, fresh_cache(p), p,
                                                    one_at_a_time(kTokens), l.refs, 1, l.scratch);
  const auto decoded = testing::run_attention_decode(l.backend, *l.attention, fresh_cache(p), p,
                                                     one_at_a_time(kTokens), l.refs, 1, l.scratch);
  ASSERT_TRUE(chained.is_ok()) << chained.status().to_string();
  ASSERT_TRUE(decoded.is_ok()) << decoded.status().to_string();
  EXPECT_EQ(decoded.value()[0].out, chained.value()[0].out);
}

} // namespace
} // namespace cookillm
