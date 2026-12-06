// cookillm-generate: run the model on a prompt of token ids and print the new token ids.

#include "cookillm/config.hpp"
#include "core/device_arena.hpp"
#include "core/host_backend.hpp"
#include "io/checkpoint.hpp"
#include "io/generation_config.hpp"
#include "io/model_config.hpp"
#include "model/model.hpp"
#include "options.hpp"
#include "runtime/generator.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#endif

#include <chrono>
#include <cstdio>
#include <memory>
#include <string>

namespace {

using cookillm::Result;
using cookillm::Status;

int fail(const Status& status) {
  std::fprintf(stderr, "cookillm-generate: %s\n", status.to_string().c_str());
  return 1;
}

Result<std::unique_ptr<cookillm::Backend>> make_backend(cookillm::generate::DeviceChoice device) {
  if (device == cookillm::generate::DeviceChoice::kHost) {
    return std::unique_ptr<cookillm::Backend>(std::make_unique<cookillm::HostBackend>());
  }
#if COOKILLM_WITH_CUDA
  Result<cookillm::CudaBackend> cuda = cookillm::CudaBackend::create();
  COOKILLM_RETURN_IF_ERROR(cuda.status());
  return std::unique_ptr<cookillm::Backend>(
      std::make_unique<cookillm::CudaBackend>(std::move(cuda).value()));
#else
  return Status(cookillm::StatusCode::kInvalidArgument,
                "this build has no CUDA backend; use --device host");
#endif
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

double gib(std::size_t bytes) {
  return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

Status run(const cookillm::generate::Options& options) {
  cookillm::ModelConfig config;
  COOKILLM_ASSIGN_OR_RETURN(config, cookillm::load_model_config(options.model_dir));
  cookillm::GenerationConfig generation_config;
  COOKILLM_ASSIGN_OR_RETURN(generation_config, cookillm::load_generation_config(options.model_dir));
  cookillm::ShardedCheckpoint checkpoint;
  COOKILLM_ASSIGN_OR_RETURN(checkpoint, cookillm::ShardedCheckpoint::open(options.model_dir));
  std::unique_ptr<cookillm::Backend> backend;
  COOKILLM_ASSIGN_OR_RETURN(backend, make_backend(options.device));

  const auto load_start = std::chrono::steady_clock::now();
  const cookillm::ModelLoadOptions load_options;
  cookillm::ModelMemory memory;
  COOKILLM_ASSIGN_OR_RETURN(memory, cookillm::model_memory(checkpoint, config.text, load_options));
  Result<cookillm::DeviceArena> weights =
      cookillm::DeviceArena::create(backend->allocator(), memory.weights);
  COOKILLM_RETURN_IF_ERROR(weights.status());
  cookillm::Model model;
  {
    // Staging is only needed while loading.
    Result<cookillm::DeviceArena> staging =
        cookillm::DeviceArena::create(backend->allocator(), memory.staging);
    COOKILLM_RETURN_IF_ERROR(staging.status());
    COOKILLM_ASSIGN_OR_RETURN(model,
                              cookillm::load_model(*backend, weights.value(), staging.value(),
                                                   checkpoint, config.text, load_options));
  }
  std::fprintf(stderr, "loaded %zu layers, %.2f GiB of weights, in %.1f s\n", model.layers.size(),
               gib(weights.value().used()), seconds_since(load_start));

  cookillm::GeneratorLimits limits;
  limits.max_tokens = static_cast<int>(options.prompt_ids.size()) + options.max_new_tokens;
  Result<cookillm::Generator> made = cookillm::Generator::create(*backend, model, limits);
  COOKILLM_RETURN_IF_ERROR(made.status());
  cookillm::Generator generator = std::move(made).value();

  cookillm::GenerateOptions generate;
  generate.max_new_tokens = options.max_new_tokens;
  generate.sampling = options.sampling;
  if (!options.ignore_eos) {
    generate.stop_ids = generation_config.eos_token_ids;
  }
  bool first = true;
  generate.on_token = [&first](std::int32_t id) {
    std::printf(first ? "%d" : " %d", id);
    std::fflush(stdout);
    first = false;
  };
  cookillm::Generation generation;
  COOKILLM_ASSIGN_OR_RETURN(generation, generator.generate(options.prompt_ids, generate));
  std::printf("\n");

  const auto prompt = static_cast<double>(options.prompt_ids.size());
  std::fprintf(stderr, "prompt: %zu tokens in %.2f s, %.2f tokens/s\n", options.prompt_ids.size(),
               generation.prompt_seconds, prompt / generation.prompt_seconds);
  if (generation.decode_steps > 0) {
    std::fprintf(stderr, "decode: %d steps in %.2f s, %.2f tokens/s\n", generation.decode_steps,
                 generation.decode_seconds, generation.decode_steps / generation.decode_seconds);
  }
  std::fprintf(stderr, "%s after %zu new tokens\n",
               generation.stopped ? "stopped on an end-of-sequence token" : "reached --max-new",
               generation.tokens.size());
  return Status::ok();
}

} // namespace

int main(int argc, char** argv) {
  Result<cookillm::generate::Options> options = cookillm::generate::parse_options(argc, argv);
  if (!options.is_ok()) {
    std::fprintf(stderr, "cookillm-generate: %s\n\n%s", options.status().message().c_str(),
                 cookillm::generate::usage());
    return 2;
  }
  const Status status = run(options.value());
  return status.is_ok() ? 0 : fail(status);
}
