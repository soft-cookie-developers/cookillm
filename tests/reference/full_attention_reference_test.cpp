// The full attention layer on the host against the reference from the model code, on layer 3 of
// the checkpoint, decoding token by token through a paged cache with scrambled blocks. Needs
// host.env and references from tools/ref/make_refs.sh; skipped otherwise.

#include "core/device_arena.hpp"
#include "core/host_backend.hpp"
#include "io/checkpoint.hpp"
#include "io/model_config.hpp"
#include "model/full_attention.hpp"
#include "support/attention_run.hpp"
#include "support/compare.hpp"
#include "support/refs.hpp"

#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

constexpr const char* kLayer = "model.language_model.layers.3.self_attn";

TEST(FullAttentionReference, HostDecodesLikeTheModelCode) {
  Result<std::string> dir = testing::model_dir();
  Result<testing::NpyF32> x = testing::load_ref(std::string("full_attention/") + kLayer + ".x.npy");
  Result<testing::NpyF32> out_ref =
      testing::load_ref(std::string("full_attention/") + kLayer + ".out.npy");
  for (const Status& status : {dir.status(), x.status(), out_ref.status()}) {
    if (!status.is_ok()) {
      GTEST_SKIP() << status.message();
    }
  }
  const ShardedCheckpoint checkpoint = ShardedCheckpoint::open(dir.value()).value();
  const ModelConfig config = load_model_config(dir.value()).value();
  HostBackend backend;
  DeviceArena weights = DeviceArena::create(backend.allocator(), std::size_t{96} << 20).value();
  DeviceArena staging = DeviceArena::create(backend.allocator(), std::size_t{48} << 20).value();
  DeviceArena scratch = DeviceArena::create(backend.allocator(), std::size_t{8} << 20).value();
  const FullAttention attention =
      load_full_attention(backend, weights, staging, checkpoint, kLayer, config.text).value();

  // Eight tokens keep the host matmuls short; blocks of 3 put them in three scrambled blocks.
  constexpr int kTokens = 8;
  const testing::DecodePlan plan(1, 3, 3);
  const KvCacheLayer cache =
      create_kv_cache_layer(backend, weights, attention, plan.blocks(), 3).value();
  std::vector<std::vector<testing::DecodePlan::Entry>> steps;
  for (int t = 0; t < kTokens; ++t) {
    steps.push_back({{0, t}});
  }
  const auto outputs =
      testing::run_attention_decode(backend, attention, cache, plan, steps, x.value(), 1, scratch);
  ASSERT_TRUE(outputs.is_ok()) << outputs.status().to_string();
  EXPECT_EQ(scratch.used(), 0u);

  const std::vector<float>& got = outputs.value()[0];
  // o_proj is a long sum: one bf16 step plus the int4_linear slack at the scale of the rows.
  const testing::CloseStats stats = testing::compare_bf16_sum(
      got, std::span(out_ref.value().values).first(got.size()), testing::kLinearAbsoluteOfRms);
  EXPECT_EQ(stats.violations, 0u) << stats.to_string();
}

} // namespace
} // namespace cookillm
