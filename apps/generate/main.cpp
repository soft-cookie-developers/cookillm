// cookillm-generate: run the model on a prompt of token ids and print the new token ids.

#include "../common/loaded_model.hpp"
#include "../common/loaded_qwen4.hpp"
#include "options.hpp"
#include "runtime/generator.hpp"
#include "runtime/qwen4_session.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <vector>

namespace {

using cookillm::Result;
using cookillm::Status;

void report(const cookillm::generate::Options& options, const cookillm::Generation& generation) {
  std::printf("\n");
  const auto prompt = static_cast<double>(options.prompt_ids.size());
  std::fprintf(stderr, "prompt: %zu tokens in %.2f s, %.2f tokens/s\n", options.prompt_ids.size(),
               generation.prompt_seconds, prompt / generation.prompt_seconds);
  if (generation.decode_steps > 0) {
    // The first new token comes from the prompt's step; the decode steps give the rest.
    const auto decoded = static_cast<double>(generation.tokens.size() - 1);
    std::fprintf(stderr, "decode: %.0f tokens in %d steps, %.2f s, %.2f tokens/s\n", decoded,
                 generation.decode_steps, generation.decode_seconds,
                 decoded / generation.decode_seconds);
  }
  if (generation.drafts > 0) {
    std::fprintf(stderr, "mtp: %d of %d drafted tokens accepted (%.1f%%)\n", generation.accepted,
                 generation.drafts, 100.0 * generation.accepted / generation.drafts);
  }
  std::fprintf(stderr, "%s after %zu new tokens\n",
               generation.stopped ? "stopped on an end-of-sequence token" : "reached --max-new",
               generation.tokens.size());
}

cookillm::GenerateOptions generate_options(const cookillm::generate::Options& options,
                                           std::vector<std::int32_t> eos_ids, bool& first) {
  cookillm::GenerateOptions generate;
  generate.max_new_tokens = options.max_new_tokens;
  generate.sampling = options.sampling;
  if (!options.ignore_eos) {
    generate.stop_ids = std::move(eos_ids);
  }
  generate.on_token = [&first](std::int32_t id) {
    std::printf(first ? "%d" : " %d", id);
    std::fflush(stdout);
    first = false;
  };
  return generate;
}

// A Qwen4 GGUF checkpoint, named by its first shard.
Status run_qwen4(const cookillm::generate::Options& options) {
  std::unique_ptr<cookillm::apps::LoadedQwen4> loaded;
  cookillm::apps::LoadOptions load;
  load.mtp = options.mtp;
  load.warm_ngram = options.warm_ngram;
  COOKILLM_ASSIGN_OR_RETURN(loaded,
                            cookillm::apps::load_qwen4(options.model_dir, options.device, load));
  std::fprintf(stderr, "loaded %zu layers, %.2f GiB of weights, in %.1f s\n",
               loaded->model.layers.size(), cookillm::apps::gib(loaded->weights->used()),
               loaded->load_seconds);
  if (options.warm_ngram) {
    std::fprintf(stderr, "n-gram table read into the page cache in %.1f s\n", loaded->warm_seconds);
  }
  cookillm::Qwen4Limits limits;
  limits.max_tokens = std::max(static_cast<int>(options.prompt_ids.size()) + options.max_new_tokens,
                               options.context);
  limits.kv = options.kv;
  limits.mtp = options.mtp;
  limits.max_step_tokens = options.step_tokens;
  if (limits.max_step_tokens == 0) {
    COOKILLM_ASSIGN_OR_RETURN(limits.max_step_tokens,
                              cookillm::apps::default_step_tokens(*loaded, limits));
  }
  const cookillm::qwen4::Mtp* mtp = loaded->mtp ? &*loaded->mtp : nullptr;
  std::size_t memory = 0;
  COOKILLM_ASSIGN_OR_RETURN(
      memory, cookillm::Qwen4Session::memory_bytes(*loaded->backend, loaded->model, limits, mtp));
  std::fprintf(stderr, "window of %d tokens, steps of %d: %.2f GiB of cache and workspace\n",
               limits.max_tokens, limits.max_step_tokens, cookillm::apps::gib(memory));
  Result<cookillm::Qwen4Session> made =
      cookillm::Qwen4Session::create(*loaded->backend, loaded->model, limits, mtp);
  COOKILLM_RETURN_IF_ERROR(made.status());
  cookillm::Qwen4Session session = std::move(made).value();
  bool first = true;
  cookillm::Generation generation;
  COOKILLM_ASSIGN_OR_RETURN(
      generation,
      session.generate(options.prompt_ids,
                       generate_options(options, {loaded->model.config.eos_token}, first)));
  report(options, generation);
  return Status::ok();
}

// A model directory in the Hugging Face layout.
Status run_model_dir(const cookillm::generate::Options& options) {
  std::unique_ptr<cookillm::apps::LoadedModel> loaded;
  COOKILLM_ASSIGN_OR_RETURN(loaded,
                            cookillm::apps::load_model_dir(options.model_dir, options.device));
  std::fprintf(stderr, "loaded %zu layers, %.2f GiB of weights, in %.1f s\n",
               loaded->model.layers.size(), cookillm::apps::gib(loaded->weights->used()),
               loaded->load_seconds);

  cookillm::GeneratorLimits limits;
  limits.max_tokens = static_cast<int>(options.prompt_ids.size()) + options.max_new_tokens;
  Result<cookillm::Generator> made =
      cookillm::Generator::create(*loaded->backend, loaded->model, limits);
  COOKILLM_RETURN_IF_ERROR(made.status());
  cookillm::Generator generator = std::move(made).value();
  bool first = true;
  cookillm::Generation generation;
  COOKILLM_ASSIGN_OR_RETURN(
      generation,
      generator.generate(options.prompt_ids,
                         generate_options(options, loaded->generation.eos_token_ids, first)));
  report(options, generation);
  return Status::ok();
}

Status run(const cookillm::generate::Options& options) {
  if (options.model_dir.ends_with(".gguf")) {
    return run_qwen4(options);
  }
  return run_model_dir(options);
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
  if (!status.is_ok()) {
    std::fprintf(stderr, "cookillm-generate: %s\n", status.to_string().c_str());
    return 1;
  }
  return 0;
}
