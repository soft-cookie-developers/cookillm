// cookillm-generate: run the model on a prompt of token ids and print the new token ids.

#include "../common/loaded_model.hpp"
#include "options.hpp"
#include "runtime/generator.hpp"

#include <cstdio>
#include <memory>

namespace {

using cookillm::Result;
using cookillm::Status;

Status run(const cookillm::generate::Options& options) {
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

  cookillm::GenerateOptions generate;
  generate.max_new_tokens = options.max_new_tokens;
  generate.sampling = options.sampling;
  if (!options.ignore_eos) {
    generate.stop_ids = loaded->generation.eos_token_ids;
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
  if (!status.is_ok()) {
    std::fprintf(stderr, "cookillm-generate: %s\n", status.to_string().c_str());
    return 1;
  }
  return 0;
}
