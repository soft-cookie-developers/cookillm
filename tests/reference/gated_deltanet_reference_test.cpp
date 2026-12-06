// The Gated DeltaNet layer on the host against tools/ref/gated_deltanet.py, which follows vLLM's
// rounding points, on layer 0 of the checkpoint. The stateful stages run on the reference's inputs
// over all of its tokens, so the state is carried the whole way. The int4 projections are slow on
// the host, so the stages that hold them run on fewer tokens here and on all of them on the GPU.
// Needs host.env and references from tools/ref/make_refs.sh; skipped otherwise.

#include "core/device_arena.hpp"
#include "core/host_backend.hpp"
#include "io/checkpoint.hpp"
#include "io/model_config.hpp"
#include "model/gated_deltanet.hpp"
#include "support/deltanet_bounds.hpp"
#include "support/deltanet_run.hpp"
#include "support/refs.hpp"

#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

constexpr const char* kLayer = "model.language_model.layers.0.linear_attn";
// How many tokens the stages with int4 projections run on.
constexpr int kProjectedTokens = 16;

struct Layer {
  // The int4 projections are dequantized once, since every test multiplies with them many times.
  HostBackend backend{HostBackendOptions{.dequantize_int4 = true}};
  // Layer 0's Gated DeltaNet takes 221 MiB with its int4 weights dequantized to bf16.
  DeviceArena weights = DeviceArena::create(backend.allocator(), std::size_t{256} << 20).value();
  DeviceArena staging = DeviceArena::create(backend.allocator(), std::size_t{48} << 20).value();
  DeviceArena state = DeviceArena::create(backend.allocator(), std::size_t{16} << 20).value();
  DeviceArena scratch = DeviceArena::create(backend.allocator(), std::size_t{64} << 20).value();
  std::optional<ShardedCheckpoint> checkpoint;
  std::optional<GatedDeltaNet> net;
  testing::DeltaNetRefs refs;
  testing::DeltaNetFacts facts;
};

class GatedDeltaNetReference : public ::testing::Test {
protected:
  // Loading the layer and |out_proj| once serves every test.
  static void SetUpTestSuite() {
    Result<std::string> dir = testing::model_dir();
    Result<testing::DeltaNetRefs> refs = testing::load_deltanet_refs(kLayer);
    if (!dir.is_ok() || !refs.is_ok()) {
      skip_reason_ = new std::string((dir.is_ok() ? refs.status() : dir.status()).message());
      return;
    }
    layer_ = new Layer;
    layer_->refs = std::move(refs).value();
    layer_->checkpoint = ShardedCheckpoint::open(dir.value()).value();
    const ModelConfig config = load_model_config(dir.value()).value();
    layer_->net = load_gated_deltanet(layer_->backend, layer_->weights, layer_->staging,
                                      *layer_->checkpoint, kLayer, config.text)
                      .value();
    layer_->facts = testing::load_deltanet_facts(*layer_->checkpoint, kLayer, *layer_->net).value();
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

  static testing::DecodeSteps one_at_a_time(int tokens) {
    testing::DecodeSteps steps;
    for (int t = 0; t < tokens; ++t) {
      steps.push_back({{0, t}});
    }
    return steps;
  }

  static void expect_within(const std::vector<testing::StageCheck>& checks) {
    for (const testing::StageCheck& check : checks) {
      EXPECT_EQ(check.stats.violations, 0u) << check.stage << ": " << check.stats.to_string();
    }
  }

  static Layer* layer_;
  static std::string* skip_reason_;
};

Layer* GatedDeltaNetReference::layer_ = nullptr;
std::string* GatedDeltaNetReference::skip_reason_ = nullptr;

TEST_F(GatedDeltaNetReference, StatefulStagesOverAllTokensMatchTheReference) {
  Layer& l = *layer_;
  const auto rows = testing::run_deltanet_stateful_on_refs(
      l.backend, *l.net, one_at_a_time(l.refs.tokens()), l.refs, 1, l.state, l.scratch);
  ASSERT_TRUE(rows.is_ok()) << rows.status().to_string();
  expect_within(testing::check_deltanet_stateful_on_refs(rows.value()[0], l.refs, l.facts));
}

TEST_F(GatedDeltaNetReference, StatelessStagesOnReferenceInputsMatchTheReference) {
  Layer& l = *layer_;
  const auto rows = testing::run_deltanet_stateless_on_refs(l.backend, *l.net, l.refs,
                                                            kProjectedTokens, l.scratch);
  ASSERT_TRUE(rows.is_ok()) << rows.status().to_string();
  expect_within(testing::check_deltanet_stateless_on_refs(rows.value(), l.refs));
}

TEST_F(GatedDeltaNetReference, ChainedStagesStayWithinWhatTheirInputsCarry) {
  Layer& l = *layer_;
  const auto rows = testing::run_deltanet_chain(l.backend, *l.net, one_at_a_time(kProjectedTokens),
                                                l.refs, 1, l.state, l.scratch);
  ASSERT_TRUE(rows.is_ok()) << rows.status().to_string();
  EXPECT_EQ(l.scratch.used(), 0u);
  EXPECT_EQ(l.state.used(), 0u);
  expect_within(testing::check_deltanet_chain(rows.value()[0], l.refs, l.facts));
}

TEST_F(GatedDeltaNetReference, DecodeIsTheChainOfItsStages) {
  Layer& l = *layer_;
  // A few tokens are enough: the two differ only in who calls the stages.
  constexpr int kTokens = 4;
  const auto chained = testing::run_deltanet_chain(l.backend, *l.net, one_at_a_time(kTokens),
                                                   l.refs, 1, l.state, l.scratch);
  const auto decoded = testing::run_deltanet_decode(l.backend, *l.net, one_at_a_time(kTokens),
                                                    l.refs, 1, l.state, l.scratch);
  ASSERT_TRUE(chained.is_ok()) << chained.status().to_string();
  ASSERT_TRUE(decoded.is_ok()) << decoded.status().to_string();
  EXPECT_EQ(decoded.value()[0].out, chained.value()[0].out);
  EXPECT_EQ(decoded.value()[0].state, chained.value()[0].state);
}

} // namespace
} // namespace cookillm
