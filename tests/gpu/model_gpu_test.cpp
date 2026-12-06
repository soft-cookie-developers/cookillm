// The model on the GPU. On its first four layers with the real embedding, final norm and lm_head:
// model_decode is the chain of its stages, and sequences sharing a generator get what they would
// alone. Then the whole model: loaded in full, it decodes a prompt to the same tokens and logits
// every time, with finite logits throughout. Built only with COOKILLM_GPU_TESTS and labelled
// "gpu"; needs host.env.

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "io/checkpoint.hpp"
#include "io/model_config.hpp"
#include "model/model.hpp"
#include "runtime/generator.hpp"
#include "support/model_checks.hpp"
#include "support/model_run.hpp"
#include "support/refs.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

// "The capital of France is" in the model's tokenizer.
const std::vector<std::int32_t> kPrompt = {760, 6511, 314, 9338, 369};

struct Loaded {
  CudaBackend backend = CudaBackend::create().value();
  std::optional<DeviceArena> weights;
  std::optional<Model> model;
  double load_seconds = 0.0;
};

// Loads `layers` of the model (all of them when negative), or gives the reason to skip.
Result<Loaded*> load(int layers) {
  Result<std::string> dir = testing::model_dir();
  COOKILLM_RETURN_IF_ERROR(dir.status());
  auto loaded = std::make_unique<Loaded>();
  const auto start = std::chrono::steady_clock::now();
  const ShardedCheckpoint checkpoint = ShardedCheckpoint::open(dir.value()).value();
  const ModelConfig config = load_model_config(dir.value()).value();
  ModelLoadOptions options;
  options.layers = layers;
  const ModelMemory memory =
      model_memory(loaded->backend, checkpoint, config.text, options).value();
  loaded->weights = DeviceArena::create(loaded->backend.allocator(), memory.weights).value();
  {
    DeviceArena staging = DeviceArena::create(loaded->backend.allocator(), memory.staging).value();
    loaded->model =
        load_model(loaded->backend, *loaded->weights, staging, checkpoint, config.text, options)
            .value();
  }
  loaded->load_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  return loaded.release();
}

// A model loaded once per suite.
template <int kLayers> class LoadedModel : public ::testing::Test {
protected:
  static void SetUpTestSuite() {
    Result<Loaded*> made = load(kLayers);
    if (!made.is_ok()) {
      skip_reason_ = new std::string(made.status().message());
      return;
    }
    loaded_ = made.value();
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

  static inline Loaded* loaded_ = nullptr;
  static inline std::string* skip_reason_ = nullptr;
};

using FirstLayersGpu = LoadedModel<4>;

TEST_F(FirstLayersGpu, DecodeIsTheChainOfItsStages) {
  // The prompt twice over runs past the first cache block's worth of attention reads.
  std::vector<std::int32_t> ids = kPrompt;
  ids.insert(ids.end(), kPrompt.begin(), kPrompt.end());
  const auto staged = testing::decode_stage_by_stage(loaded_->backend, *loaded_->model, ids);
  const auto decoded = testing::decode_with_generator(loaded_->backend, *loaded_->model, ids);
  ASSERT_TRUE(staged.is_ok()) << staged.status().to_string();
  ASSERT_TRUE(decoded.is_ok()) << decoded.status().to_string();
  for (std::size_t t = 0; t < ids.size(); ++t) {
    EXPECT_EQ(decoded.value()[t], staged.value()[t]) << "token " << t;
  }
}

TEST_F(FirstLayersGpu, SequencesSharingAGeneratorGetWhatTheyWouldAlone) {
  std::vector<std::int32_t> a = kPrompt;
  a.insert(a.end(), kPrompt.begin(), kPrompt.end());
  testing::expect_sequences_kept_apart(loaded_->backend, *loaded_->model, a,
                                       {kPrompt[3], kPrompt[4], kPrompt[0], kPrompt[1]});
}

using WholeModelGpu = LoadedModel<-1>;

TEST_F(WholeModelGpu, DecodesThePromptTheSameWayEveryTime) {
  const Model& model = *loaded_->model;
  ASSERT_EQ(model.layers.size(), static_cast<std::size_t>(model.config.num_hidden_layers));
  std::cout << "loaded " << model.layers.size() << " layers, "
            << static_cast<double>(loaded_->weights->used()) / (1 << 30) << " GiB, in "
            << loaded_->load_seconds << " s\n";

  const auto first = testing::decode_with_generator(loaded_->backend, model, kPrompt);
  const auto second = testing::decode_with_generator(loaded_->backend, model, kPrompt);
  ASSERT_TRUE(first.is_ok()) << first.status().to_string();
  ASSERT_TRUE(second.is_ok()) << second.status().to_string();
  for (std::size_t t = 0; t < kPrompt.size(); ++t) {
    const std::vector<float>& logits = first.value()[t];
    EXPECT_TRUE(std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }))
        << "token " << t;
    EXPECT_EQ(second.value()[t], logits) << "token " << t;
  }

  GeneratorLimits limits;
  limits.max_tokens = static_cast<int>(kPrompt.size()) + 32;
  Generator generator = Generator::create(loaded_->backend, model, limits).value();
  GenerateOptions options;
  options.max_new_tokens = 32;
  const Generation once = generator.generate(kPrompt, options).value();
  const Generation again = generator.generate(kPrompt, options).value();
  EXPECT_EQ(again.tokens, once.tokens);
  std::cout << "greedy:";
  for (const std::int32_t id : once.tokens) {
    std::cout << ' ' << id;
  }
  std::cout << "\nprompt " << kPrompt.size() / once.prompt_seconds << " tokens/s, decode "
            << once.decode_steps / once.decode_seconds << " tokens/s\n";
}

} // namespace
} // namespace cookillm
