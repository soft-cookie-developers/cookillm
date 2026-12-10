// The scratch a Qwen4 step takes against qwen4::scratch_bytes, which sizes the arena: a CUDA graph
// bakes in its pointers, so the arena cannot grow, and every byte the bound adds beyond what a step
// takes is memory a session cannot spend on a longer step. Steps of decode rows beside a long run
// at several sizes and windows must fit the bound and come close to it. Built only with
// COOKILLM_GPU_TESTS and labelled "gpu"; needs COOKILLM_GGUF_PATH in host.env.

#include "core/cuda_backend.hpp"
#include "core/device_arena.hpp"
#include "io/gguf_checkpoint.hpp"
#include "model/qwen4/config.hpp"
#include "model/qwen4/linear.hpp"
#include "model/qwen4/model.hpp"
#include "support/host_env.hpp"

#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace cookillm {
namespace {

struct Loaded {
  CudaBackend backend = CudaBackend::create().value();
  GgufCheckpoint checkpoint;
  std::optional<DeviceArena> weights;
  qwen4::Model model;
};

class Qwen4ScratchGpu : public ::testing::Test {
protected:
  static void SetUpTestSuite() {
    const std::string path = testing::host_env("COOKILLM_GGUF_PATH");
    if (path.empty()) {
      skip_reason_ = new std::string("COOKILLM_GGUF_PATH is not set in host.env");
      return;
    }
    auto loaded = std::make_unique<Loaded>();
    loaded->checkpoint = GgufCheckpoint::open(path).value();
    const qwen4::Config config = qwen4::parse_config(loaded->checkpoint.shards().front()).value();
    loaded->weights =
        DeviceArena::create(loaded->backend.allocator(),
                            qwen4::model_weight_bytes(loaded->checkpoint, config).value())
            .value();
    loaded->model =
        qwen4::load_model(loaded->backend, *loaded->weights, loaded->checkpoint, config).value();
    loaded_ = loaded.release();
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

struct Case {
  std::int64_t capacity;
  std::int64_t n;
  qwen4::KvFormat kv;
};

// One decode row of slot 0, then the rest of the step as one run of slot 1's first tokens: the
// mix a serving step has when a prompt is read beside a sequence that decodes.
TEST_F(Qwen4ScratchGpu, StepsFitTheBoundAndComeCloseToIt) {
  Backend& backend = loaded_->backend;
  const qwen4::Model& model = loaded_->model;
  const qwen4::Config& config = model.config;
  const std::vector<Case> cases = {
      {4096, 8, qwen4::KvFormat::kF16},      {4096, 256, qwen4::KvFormat::kF16},
      {4096, 1024, qwen4::KvFormat::kF16},   {65536, 256, qwen4::KvFormat::kF16},
      {65536, 1024, qwen4::KvFormat::kF16},  {65536, 2048, qwen4::KvFormat::kF16},
      {65536, 2048, qwen4::KvFormat::kQ4_0},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE("capacity " + std::to_string(c.capacity) + ", " + std::to_string(c.n) + " rows, " +
                 (c.kv == qwen4::KvFormat::kF16 ? "f16" : "q4_0"));
    DeviceArena cache_arena =
        DeviceArena::create(backend.allocator(), qwen4::cache_bytes(config, 2, c.capacity, c.kv))
            .value();
    const qwen4::Cache cache =
        qwen4::create_cache(backend, cache_arena, config, 2, c.capacity, c.kv).value();
    const std::size_t bound = qwen4::scratch_bytes(backend, model, c.n, c.capacity);
    const std::size_t inputs = qwen4::step_input_bytes(config, c.n);
    DeviceArena scratch = DeviceArena::create(backend.allocator(), bound + inputs).value();
    DeviceArena logits_arena =
        DeviceArena::create(backend.allocator(), 2 * model.vocab() * sizeof(float)).value();
    const TensorView logits =
        qwen4::allocate(backend, logits_arena, DType::kF32, Dims({2, model.vocab()})).value();

    std::vector<std::int32_t> tokens(static_cast<std::size_t>(c.n));
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      tokens[i] = static_cast<std::int32_t>((i * 7919 + 13) % 100000);
    }
    std::vector<qwen4::StepRow> rows;
    rows.push_back({tokens[0], 0, 0, {}, true});
    for (std::int64_t i = 1; i < c.n; ++i) {
      const auto at = static_cast<std::size_t>(i);
      rows.push_back({tokens[at], 1, static_cast<std::int32_t>(i - 1),
                      std::span<const std::int32_t>(tokens).subspan(1, at - 1), i + 1 == c.n});
    }
    ASSERT_TRUE(qwen4::decode(backend, scratch, logits, rows, model, cache).is_ok());
    const std::size_t taken = scratch.high_water() - inputs;
    std::cout << "capacity " << c.capacity << ", " << c.n << " rows: took " << taken
              << " bytes of a bound of " << bound << "\n";
    EXPECT_LE(taken, bound);
    // The bound counts the long run as the whole step and the streams the step keeps in scratch;
    // what it adds beyond the step is the run's one row and alignment.
    EXPECT_GE(static_cast<double>(taken), 0.97 * static_cast<double>(bound));
  }
}

} // namespace
} // namespace cookillm
