// The full attention layer on the GPU against the reference from the model code, on layer 3 of the
// checkpoint: all reference tokens decoded one at a time through scrambled cache blocks, then two
// sequences decoded together with one lagging the other. Built only with COOKILLM_GPU_TESTS and
// labelled "gpu"; needs host.env and references from tools/ref/make_refs.sh.

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "io/checkpoint.hpp"
#include "io/model_config.hpp"
#include "model/full_attention.hpp"
#include "support/attention_run.hpp"
#include "support/compare.hpp"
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
    Result<testing::NpyF32> x =
        testing::load_ref(std::string("full_attention/") + kLayer + ".x.npy");
    Result<testing::NpyF32> out =
        testing::load_ref(std::string("full_attention/") + kLayer + ".out.npy");
    for (const Status& status : {dir.status(), x.status(), out.status()}) {
      if (!status.is_ok()) {
        GTEST_SKIP() << status.message();
      }
    }
    x_ = std::move(x).value();
    out_ = std::move(out).value();
    const ShardedCheckpoint checkpoint = ShardedCheckpoint::open(dir.value()).value();
    const ModelConfig config = load_model_config(dir.value()).value();
    attention_ =
        load_full_attention(backend_, weights_, staging_, checkpoint, kLayer, config.text).value();
  }

  int tokens() const { return static_cast<int>(x_.shape[0]); }

  // Decodes `steps` through a fresh cache sized for `seqs` sequences of every reference token, and
  // checks each sequence's rows against the reference.
  void decode_and_compare(const std::vector<std::vector<testing::DecodePlan::Entry>>& steps,
                          int seqs) {
    const int max_blocks = (tokens() + kBlockSize - 1) / kBlockSize;
    const testing::DecodePlan plan(seqs, max_blocks, kBlockSize);
    const KvCacheLayer cache =
        create_kv_cache_layer(backend_, weights_, *attention_, plan.blocks(), kBlockSize).value();
    const auto outputs = testing::run_attention_decode(backend_, *attention_, cache, plan, steps,
                                                       x_, seqs, scratch_);
    ASSERT_TRUE(outputs.is_ok()) << outputs.status().to_string();
    EXPECT_EQ(scratch_.used(), 0u);
    for (int s = 0; s < seqs; ++s) {
      const std::vector<float>& got = outputs.value()[static_cast<std::size_t>(s)];
      ASSERT_EQ(got.size(), out_.values.size()) << "sequence " << s;
      // o_proj is a long sum: one bf16 step plus the int4_linear slack at the scale of the rows.
      const testing::CloseStats stats =
          testing::compare_bf16_sum(got, out_.values, testing::kLinearAbsoluteOfRms);
      EXPECT_EQ(stats.violations, 0u) << "sequence " << s << ": " << stats.to_string();
    }
  }

  CudaBackend backend_ = CudaBackend::create().value();
  DeviceArena weights_ = DeviceArena::create(backend_.allocator(), std::size_t{96} << 20).value();
  DeviceArena staging_ = DeviceArena::create(backend_.allocator(), std::size_t{48} << 20).value();
  DeviceArena scratch_ = DeviceArena::create(backend_.allocator(), std::size_t{8} << 20).value();
  std::optional<FullAttention> attention_;
  testing::NpyF32 x_;
  testing::NpyF32 out_;
};

TEST_F(FullAttentionGpu, DecodesOneTokenAtATimeLikeTheModelCode) {
  std::vector<std::vector<testing::DecodePlan::Entry>> steps;
  for (int t = 0; t < tokens(); ++t) {
    steps.push_back({{0, t}});
  }
  decode_and_compare(steps, 1);
}

TEST_F(FullAttentionGpu, DecodesTwoSequencesAtDifferentLengthsInOneBatch) {
  std::vector<std::vector<testing::DecodePlan::Entry>> steps;
  for (int step = 0; step < tokens() + kLag; ++step) {
    std::vector<testing::DecodePlan::Entry> entries;
    // The lagging sequence goes first in some steps, so batch rows do not follow sequence ids.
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
  decode_and_compare(steps, 2);
}

} // namespace
} // namespace cookillm
