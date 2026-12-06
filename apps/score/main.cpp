// cookillm-score: teacher-forced log probabilities and free-running greedy tokens over a prompt
// and its reference continuation, for comparing the engine with recorded goldens.

#include "../common/loaded_model.hpp"
#include "options.hpp"
#include "runtime/generator.hpp"
#include "runtime/logprobs.hpp"
#include "runtime/sampler.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <memory>
#include <span>
#include <vector>

namespace {

using cookillm::Result;
using cookillm::Status;

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

Status print_top(int position, std::span<const float> logits, int top) {
  std::vector<cookillm::TokenLogprob> tokens;
  COOKILLM_ASSIGN_OR_RETURN(tokens, cookillm::top_logprobs(logits, top));
  std::printf("T %d", position);
  for (const cookillm::TokenLogprob& token : tokens) {
    std::printf(" %d:%.6f", token.id, token.logprob);
  }
  std::printf("\n");
  return Status::ok();
}

Status run(const cookillm::score::Options& options) {
  std::unique_ptr<cookillm::apps::LoadedModel> loaded;
  COOKILLM_ASSIGN_OR_RETURN(loaded,
                            cookillm::apps::load_model_dir(options.model_dir, options.device));
  const cookillm::Model& model = loaded->model;
  const auto total = static_cast<int>(options.ids.size());
  const int continuation = total - options.prompt_tokens;

  // What one sequence of this length needs, which is what serving it alone would take.
  cookillm::GeneratorLimits single;
  single.max_tokens = total;
  const std::size_t weights = loaded->weights->used();
  const std::size_t one_sequence = cookillm::Generator::memory_bytes(model, single);
  std::fprintf(stderr,
               "memory: %.2f GiB of weights + %.2f GiB of cache and workspace for one sequence "
               "of %d tokens = %.2f GiB\n",
               cookillm::apps::gib(weights), cookillm::apps::gib(one_sequence), total,
               cookillm::apps::gib(weights + one_sequence));

  cookillm::GeneratorLimits limits;
  limits.max_seqs = 2;
  limits.max_tokens = total;
  Result<cookillm::Generator> made = cookillm::Generator::create(*loaded->backend, model, limits);
  COOKILLM_RETURN_IF_ERROR(made.status());
  cookillm::Generator generator = std::move(made).value();
  Result<cookillm::Sampler> made_sampler = cookillm::Sampler::create({});
  COOKILLM_RETURN_IF_ERROR(made_sampler.status());
  cookillm::Sampler greedy = std::move(made_sampler).value();

  int forced = 0;
  int free_running = 0;
  COOKILLM_ASSIGN_OR_RETURN(forced, generator.add_sequence());
  COOKILLM_ASSIGN_OR_RETURN(free_running, generator.add_sequence());
  const std::array<int, 2> seqs = {forced, free_running};
  const auto vocab = static_cast<std::size_t>(model.vocab());

  const auto prompt_start = std::chrono::steady_clock::now();
  std::vector<float> logits;
  for (int p = 0; p < options.prompt_tokens; ++p) {
    const std::array<std::int32_t, 2> ids = {options.ids[p], options.ids[p]};
    COOKILLM_ASSIGN_OR_RETURN(logits, generator.step(seqs, ids));
  }
  const double prompt_seconds = seconds_since(prompt_start);

  const auto decode_start = std::chrono::steady_clock::now();
  std::vector<std::int32_t> generated;
  for (int i = 0; i < continuation; ++i) {
    const std::span<const float> all(logits);
    COOKILLM_RETURN_IF_ERROR(print_top(i, all.subspan(0, vocab), options.top));
    std::int32_t next = 0;
    COOKILLM_ASSIGN_OR_RETURN(next, greedy.sample(all.subspan(vocab, vocab)));
    generated.push_back(next);
    if (i + 1 < continuation) {
      const std::array<std::int32_t, 2> ids = {options.ids[options.prompt_tokens + i], next};
      COOKILLM_ASSIGN_OR_RETURN(logits, generator.step(seqs, ids));
    }
  }
  const double decode_seconds = seconds_since(decode_start);

  std::printf("G");
  for (const std::int32_t id : generated) {
    std::printf(" %d", id);
  }
  std::printf("\n");

  std::fprintf(stderr, "loaded in %.1f s; prompt: %d steps of 2 sequences in %.2f s\n",
               loaded->load_seconds, options.prompt_tokens, prompt_seconds);
  if (continuation > 1) {
    std::fprintf(stderr, "continuation: %d steps of 2 sequences in %.2f s, %.2f steps/s\n",
                 continuation - 1, decode_seconds, (continuation - 1) / decode_seconds);
  }
  return Status::ok();
}

} // namespace

int main(int argc, char** argv) {
  Result<cookillm::score::Options> options = cookillm::score::parse_options(argc, argv);
  if (!options.is_ok()) {
    std::fprintf(stderr, "cookillm-score: %s\n\n%s", options.status().message().c_str(),
                 cookillm::score::usage());
    return 2;
  }
  const Status status = run(options.value());
  if (!status.is_ok()) {
    std::fprintf(stderr, "cookillm-score: %s\n", status.to_string().c_str());
    return 1;
  }
  return 0;
}
