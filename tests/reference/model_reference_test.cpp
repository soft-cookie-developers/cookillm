// The model's wiring on the host, on its first four layers (three Gated DeltaNet layers, then
// the first full attention layer) with the real embedding, final norm and lm_head: model_decode
// is the chain of the stages the earlier tests check one by one, and sequences that share a
// generator, its cache and reused slots get exactly what they would alone. The whole model runs
// on the GPU. Needs host.env; skipped otherwise.

#include "core/device_arena.hpp"
#include "core/host_backend.hpp"
#include "io/checkpoint.hpp"
#include "io/model_config.hpp"
#include "model/model.hpp"
#include "support/model_checks.hpp"
#include "support/model_run.hpp"
#include "support/refs.hpp"

#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

constexpr int kLayers = 4;
// "The capital of France is" in the model's tokenizer.
const std::vector<std::int32_t> kPrompt = {760, 6511, 314, 9338, 369};

struct Loaded {
  // The int4 projections are dequantized once, since every test multiplies with them many times.
  HostBackend backend{HostBackendOptions{.dequantize_int4 = true}};
  std::optional<DeviceArena> weights;
  std::optional<Model> model;
};

class ModelReference : public ::testing::Test {
protected:
  // Loading the layers once serves every test.
  static void SetUpTestSuite() {
    Result<std::string> dir = testing::model_dir();
    if (!dir.is_ok()) {
      skip_reason_ = new std::string(dir.status().message());
      return;
    }
    loaded_ = new Loaded;
    const ShardedCheckpoint checkpoint = ShardedCheckpoint::open(dir.value()).value();
    const ModelConfig config = load_model_config(dir.value()).value();
    ModelLoadOptions options;
    options.layers = kLayers;
    const ModelMemory memory =
        model_memory(loaded_->backend, checkpoint, config.text, options).value();
    loaded_->weights = DeviceArena::create(loaded_->backend.allocator(), memory.weights).value();
    DeviceArena staging = DeviceArena::create(loaded_->backend.allocator(), memory.staging).value();
    loaded_->model =
        load_model(loaded_->backend, *loaded_->weights, staging, checkpoint, config.text, options)
            .value();
  }

  static void TearDownTestSuite() {
    delete loaded_;
    loaded_ = nullptr;
    delete skip_reason_;
    skip_reason_ = nullptr;
  }

  void SetUp() override {
    if (skip_reason_ != nullptr) {
      GTEST_SKIP() << *skip_reason_;
    }
  }

  static Loaded* loaded_;
  static std::string* skip_reason_;
};

Loaded* ModelReference::loaded_ = nullptr;
std::string* ModelReference::skip_reason_ = nullptr;

TEST_F(ModelReference, LoadsTheLayersItWasAskedFor) {
  const Model& model = *loaded_->model;
  ASSERT_EQ(model.layers.size(), static_cast<std::size_t>(kLayers));
  for (int i = 0; i < kLayers; ++i) {
    const bool attention =
        std::holds_alternative<FullAttention>(model.layers[static_cast<std::size_t>(i)].mixer);
    EXPECT_EQ(attention, i == 3) << "layer " << i;
  }
  EXPECT_EQ(model.vocab(), 248320);
  // Everything the arena holds was sized from the checkpoint, with room left only for the
  // temporary copy a GPU load makes of one projection.
  EXPECT_LE(loaded_->weights->used(), loaded_->weights->capacity());
}

// Each host step runs the int4 and int8 projections on the CPU, so these tests take the fewest
// tokens that show each property: a second token, which reads the state and cache the first left;
// a shared step; and a reused slot. The GPU tests run longer sequences.

TEST_F(ModelReference, DecodeIsTheChainOfItsStages) {
  const std::vector<std::int32_t> ids(kPrompt.begin(), kPrompt.begin() + 2);
  const auto staged = testing::decode_stage_by_stage(loaded_->backend, *loaded_->model, ids);
  const auto decoded = testing::decode_with_generator(loaded_->backend, *loaded_->model, ids);
  ASSERT_TRUE(staged.is_ok()) << staged.status().to_string();
  ASSERT_TRUE(decoded.is_ok()) << decoded.status().to_string();
  for (std::size_t t = 0; t < ids.size(); ++t) {
    EXPECT_EQ(decoded.value()[t], staged.value()[t]) << "token " << t;
  }
}

TEST_F(ModelReference, SequencesSharingAGeneratorGetWhatTheyWouldAlone) {
  testing::expect_sequences_kept_apart(loaded_->backend, *loaded_->model, {kPrompt[0], kPrompt[1]},
                                       {kPrompt[3]});
}

} // namespace
} // namespace cookillm
