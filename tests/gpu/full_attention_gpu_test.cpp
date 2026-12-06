// The full attention layer on the GPU against the reference from the model code, on layer 3 of the
// checkpoint: all reference tokens decoded one at a time through scrambled cache blocks, then two
// sequences decoded together with one trailing the other. Each stage is checked on its own: fed the
// reference's inputs, and in the chain with the error its inputs carry. Built only with
// COOKILLM_GPU_TESTS and labelled "gpu"; needs host.env and references from
// tools/ref/make_refs.sh.

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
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
constexpr int kBlockSize = 16;
constexpr int kLag = 5; // how many tokens the second sequence trails the first

class FullAttentionGpu : public ::testing::Test {
protected:
  void SetUp() override {
    Result<std::string> dir = testing::model_dir();
    Result<testing::AttentionRefs> refs = testing::load_attention_refs(kLayer);
    if (!dir.is_ok() || !refs.is_ok()) {
      GTEST_SKIP() << (dir.is_ok() ? refs.status() : dir.status()).message();
    }
    refs_ = std::move(refs).value();
    checkpoint_ = ShardedCheckpoint::open(dir.value()).value();
    const ModelConfig config = load_model_config(dir.value()).value();
    attention_ =
        load_full_attention(backend_, weights_, staging_, *checkpoint_, kLayer, config.text)
            .value();
    facts_ = testing::load_attention_facts(*checkpoint_, kLayer, *attention_).value();
  }

  int tokens() const { return refs_.tokens(); }

  testing::DecodePlan plan(int seqs) const {
    return {seqs, (tokens() + kBlockSize - 1) / kBlockSize, kBlockSize};
  }
  KvCacheLayer fresh_cache(const testing::DecodePlan& p) {
    return create_kv_cache_layer(backend_, weights_, *attention_, p.blocks(), kBlockSize).value();
  }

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

  void expect_chain_within_bounds(const testing::DecodeSteps& steps, int seqs) {
    const testing::DecodePlan p = plan(seqs);
    const auto rows = testing::run_attention_chain(backend_, *attention_, fresh_cache(p), p, steps,
                                                   refs_, seqs, scratch_);
    ASSERT_TRUE(rows.is_ok()) << rows.status().to_string();
    EXPECT_EQ(scratch_.used(), 0u);
    for (int s = 0; s < seqs; ++s) {
      for (const testing::StageCheck& check :
           testing::check_chain(rows.value()[static_cast<std::size_t>(s)], refs_, facts_)) {
        EXPECT_EQ(check.stats.violations, 0u)
            << "sequence " << s << ", " << check.stage << ": " << check.stats.to_string();
      }
    }
  }

  CudaBackend backend_ = CudaBackend::create().value();
  DeviceArena weights_ = DeviceArena::create(backend_.allocator(), std::size_t{96} << 20).value();
  DeviceArena staging_ = DeviceArena::create(backend_.allocator(), std::size_t{48} << 20).value();
  DeviceArena scratch_ = DeviceArena::create(backend_.allocator(), std::size_t{8} << 20).value();
  std::optional<ShardedCheckpoint> checkpoint_;
  std::optional<FullAttention> attention_;
  testing::AttentionRefs refs_;
  testing::AttentionLayerFacts facts_;
};

TEST_F(FullAttentionGpu, ChainedStagesStayWithinWhatTheirInputsCarry) {
  expect_chain_within_bounds(one_at_a_time(), 1);
}

TEST_F(FullAttentionGpu, TwoSequencesAtDifferentLengthsInOneBatch) {
  expect_chain_within_bounds(staggered(), 2);
}

TEST_F(FullAttentionGpu, StagesOnReferenceInputsMatchTheReference) {
  const testing::DecodePlan p = plan(1);
  const auto rows = testing::run_attention_stages_on_refs(backend_, *attention_, fresh_cache(p), p,
                                                          one_at_a_time(), refs_, 1, scratch_);
  ASSERT_TRUE(rows.is_ok()) << rows.status().to_string();
  for (const testing::StageCheck& check : testing::check_stages_on_refs(rows.value()[0], refs_)) {
    EXPECT_EQ(check.stats.violations, 0u) << check.stage << ": " << check.stats.to_string();
  }
}

TEST_F(FullAttentionGpu, DecodeIsTheChainOfItsStages) {
  for (const auto& [steps, seqs] : {std::pair{one_at_a_time(), 1}, std::pair{staggered(), 2}}) {
    const testing::DecodePlan p = plan(seqs);
    const auto chained = testing::run_attention_chain(backend_, *attention_, fresh_cache(p), p,
                                                      steps, refs_, seqs, scratch_);
    const auto decoded = testing::run_attention_decode(backend_, *attention_, fresh_cache(p), p,
                                                       steps, refs_, seqs, scratch_);
    ASSERT_TRUE(chained.is_ok()) << chained.status().to_string();
    ASSERT_TRUE(decoded.is_ok()) << decoded.status().to_string();
    for (int s = 0; s < seqs; ++s) {
      EXPECT_EQ(decoded.value()[static_cast<std::size_t>(s)].out,
                chained.value()[static_cast<std::size_t>(s)].out)
          << "sequence " << s;
    }
  }
}

} // namespace
} // namespace cookillm
