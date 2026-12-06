// The Gated DeltaNet layer on the GPU against tools/ref/gated_deltanet.py, which follows vLLM's
// rounding points, on layer 0 of the checkpoint: every reference token decoded one at a time, then
// two sequences decoded together with one trailing the other, so each carries its own state across
// all of them. Each stage is checked on its own: fed the reference's inputs, and in the chain with
// the error its inputs carry. Built only with COOKILLM_GPU_TESTS and labelled "gpu"; needs host.env
// and references from tools/ref/make_refs.sh.

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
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
constexpr int kLag = 5; // how many tokens the second sequence trails the first

class GatedDeltaNetGpu : public ::testing::Test {
protected:
  void SetUp() override {
    Result<std::string> dir = testing::model_dir();
    Result<testing::DeltaNetRefs> refs = testing::load_deltanet_refs(kLayer);
    if (!dir.is_ok() || !refs.is_ok()) {
      GTEST_SKIP() << (dir.is_ok() ? refs.status() : dir.status()).message();
    }
    refs_ = std::move(refs).value();
    checkpoint_ = ShardedCheckpoint::open(dir.value()).value();
    const ModelConfig config = load_model_config(dir.value()).value();
    net_ = load_gated_deltanet(backend_, weights_, staging_, *checkpoint_, kLayer, config.text)
               .value();
    facts_ = testing::load_deltanet_facts(*checkpoint_, kLayer, *net_).value();
  }

  int tokens() const { return refs_.tokens(); }

  testing::DecodeSteps one_at_a_time() const {
    testing::DecodeSteps steps;
    for (int t = 0; t < tokens(); ++t) {
      steps.push_back({{0, t}});
    }
    return steps;
  }

  // Sequence 1 trails sequence 0 by kLag tokens, and goes first in odd steps, so batch rows do
  // not follow sequence ids.
  testing::DecodeSteps staggered() const {
    testing::DecodeSteps steps;
    for (int step = 0; step < tokens() + kLag; ++step) {
      std::vector<testing::DecodePlan::Entry> entries;
      if (step >= kLag && step % 2 == 1) {
        entries.push_back({1, step - kLag});
      }
      if (step < tokens()) {
        entries.push_back({0, step});
      }
      if (step >= kLag && step % 2 == 0) {
        entries.push_back({1, step - kLag});
      }
      steps.push_back(entries);
    }
    return steps;
  }

  static void expect_within(const std::vector<testing::StageCheck>& checks, int seq) {
    for (const testing::StageCheck& check : checks) {
      EXPECT_EQ(check.stats.violations, 0u)
          << "sequence " << seq << ", " << check.stage << ": " << check.stats.to_string();
    }
  }

  void expect_chain_within_bounds(const testing::DecodeSteps& steps, int seqs) {
    const auto rows =
        testing::run_deltanet_chain(backend_, *net_, steps, refs_, seqs, state_, scratch_);
    ASSERT_TRUE(rows.is_ok()) << rows.status().to_string();
    EXPECT_EQ(scratch_.used(), 0u);
    EXPECT_EQ(state_.used(), 0u);
    for (int s = 0; s < seqs; ++s) {
      expect_within(
          testing::check_deltanet_chain(rows.value()[static_cast<std::size_t>(s)], refs_, facts_),
          s);
    }
  }

  CudaBackend backend_ = CudaBackend::create().value();
  DeviceArena weights_ = DeviceArena::create(backend_.allocator(), std::size_t{128} << 20).value();
  DeviceArena staging_ = DeviceArena::create(backend_.allocator(), std::size_t{48} << 20).value();
  DeviceArena state_ = DeviceArena::create(backend_.allocator(), std::size_t{16} << 20).value();
  DeviceArena scratch_ = DeviceArena::create(backend_.allocator(), std::size_t{64} << 20).value();
  std::optional<ShardedCheckpoint> checkpoint_;
  std::optional<GatedDeltaNet> net_;
  testing::DeltaNetRefs refs_;
  testing::DeltaNetFacts facts_;
};

TEST_F(GatedDeltaNetGpu, ChainedStagesStayWithinWhatTheirInputsCarry) {
  expect_chain_within_bounds(one_at_a_time(), 1);
}

TEST_F(GatedDeltaNetGpu, TwoSequencesAtDifferentLengthsInOneBatch) {
  expect_chain_within_bounds(staggered(), 2);
}

TEST_F(GatedDeltaNetGpu, StatefulStagesOverAllTokensMatchTheReference) {
  const auto rows = testing::run_deltanet_stateful_on_refs(backend_, *net_, one_at_a_time(), refs_,
                                                           1, state_, scratch_);
  ASSERT_TRUE(rows.is_ok()) << rows.status().to_string();
  expect_within(testing::check_deltanet_stateful_on_refs(rows.value()[0], refs_, facts_), 0);
}

TEST_F(GatedDeltaNetGpu, StatelessStagesOnReferenceInputsMatchTheReference) {
  const auto rows =
      testing::run_deltanet_stateless_on_refs(backend_, *net_, refs_, tokens(), scratch_);
  ASSERT_TRUE(rows.is_ok()) << rows.status().to_string();
  expect_within(testing::check_deltanet_stateless_on_refs(rows.value(), refs_), 0);
}

TEST_F(GatedDeltaNetGpu, DecodeIsTheChainOfItsStages) {
  for (const auto& [steps, seqs] : {std::pair{one_at_a_time(), 1}, std::pair{staggered(), 2}}) {
    const auto chained =
        testing::run_deltanet_chain(backend_, *net_, steps, refs_, seqs, state_, scratch_);
    const auto decoded =
        testing::run_deltanet_decode(backend_, *net_, steps, refs_, seqs, state_, scratch_);
    ASSERT_TRUE(chained.is_ok()) << chained.status().to_string();
    ASSERT_TRUE(decoded.is_ok()) << decoded.status().to_string();
    for (int s = 0; s < seqs; ++s) {
      const auto i = static_cast<std::size_t>(s);
      EXPECT_EQ(decoded.value()[i].out, chained.value()[i].out) << "sequence " << s;
      EXPECT_EQ(decoded.value()[i].state, chained.value()[i].state) << "sequence " << s;
    }
  }
}

} // namespace
} // namespace cookillm
