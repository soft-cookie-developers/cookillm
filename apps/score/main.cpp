// cookillm-score: teacher-forced log probabilities and free-running greedy tokens over a prompt
// and its reference continuation, for comparing the engine with recorded goldens.

#include "../common/loaded_model.hpp"
#include "../common/loaded_qwen4.hpp"
#include "options.hpp"
#include "runtime/generator.hpp"
#include "runtime/logprobs.hpp"
#include "runtime/qwen4_session.hpp"
#include "runtime/sampler.hpp"

#include <algorithm>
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

// Feeds the prompt to two sequences, then scores the reference continuation on the first and
// decodes greedily on the second. Prints the top log probabilities and the greedy tokens.
template <typename Session>
Status score(Session& session, std::size_t vocab, double load_seconds,
             const cookillm::score::Options& options) {
  const auto total = static_cast<int>(options.ids.size());
  const int continuation = total - options.prompt_tokens;
  Result<cookillm::Sampler> made_sampler = cookillm::Sampler::create({});
  COOKILLM_RETURN_IF_ERROR(made_sampler.status());
  cookillm::Sampler greedy = std::move(made_sampler).value();

  int forced = 0;
  int free_running = 0;
  COOKILLM_ASSIGN_OR_RETURN(forced, session.add_sequence());
  COOKILLM_ASSIGN_OR_RETURN(free_running, session.add_sequence());
  const std::array<int, 2> seqs = {forced, free_running};

  const auto prompt_start = std::chrono::steady_clock::now();
  // The prompt goes to both sequences in runs: each step takes half its tokens from each.
  std::vector<float> logits;
  const int run = std::max(1, session.max_step_tokens() / 2);
  int prompt_steps = 0;
  for (int p = 0; p < options.prompt_tokens; p += run) {
    const int count = std::min(run, options.prompt_tokens - p);
    std::vector<int> step_seqs;
    std::vector<std::int32_t> ids;
    for (const int seq : seqs) {
      for (int j = 0; j < count; ++j) {
        step_seqs.push_back(seq);
        ids.push_back(options.ids[p + j]);
      }
    }
    COOKILLM_ASSIGN_OR_RETURN(logits, session.step(step_seqs, ids));
    ++prompt_steps;
    if (p + count == options.prompt_tokens) {
      // The rows of each sequence's last prompt token: count - 1 and 2 * count - 1.
      std::vector<float> last(2 * vocab);
      std::copy_n(logits.begin() + static_cast<std::ptrdiff_t>((count - 1) * vocab), vocab,
                  last.begin());
      std::copy_n(logits.begin() + static_cast<std::ptrdiff_t>((2 * count - 1) * vocab), vocab,
                  last.begin() + static_cast<std::ptrdiff_t>(vocab));
      logits = std::move(last);
    }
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
      COOKILLM_ASSIGN_OR_RETURN(logits, session.step(seqs, ids));
    }
  }
  const double decode_seconds = seconds_since(decode_start);

  std::printf("G");
  for (const std::int32_t id : generated) {
    std::printf(" %d", id);
  }
  std::printf("\n");

  std::fprintf(stderr, "loaded in %.1f s; prompt: %d tokens in %d steps of 2 sequences in %.2f s\n",
               load_seconds, options.prompt_tokens, prompt_steps, prompt_seconds);
  if (continuation > 1) {
    std::fprintf(stderr, "continuation: %d steps of 2 sequences in %.2f s, %.2f steps/s\n",
                 continuation - 1, decode_seconds, (continuation - 1) / decode_seconds);
  }
  return Status::ok();
}

void print_memory(std::size_t weights, std::size_t one_sequence, int tokens) {
  std::fprintf(stderr,
               "memory: %.2f GiB of weights + %.2f GiB of cache and workspace for one sequence "
               "of %d tokens = %.2f GiB\n",
               cookillm::apps::gib(weights), cookillm::apps::gib(one_sequence), tokens,
               cookillm::apps::gib(weights + one_sequence));
}

// A Qwen4 GGUF checkpoint, named by its first shard.
Status run_qwen4(const cookillm::score::Options& options) {
  std::unique_ptr<cookillm::apps::LoadedQwen4> loaded;
  COOKILLM_ASSIGN_OR_RETURN(loaded, cookillm::apps::load_qwen4(options.model_dir, options.device));
  const auto total = static_cast<int>(options.ids.size());
  cookillm::Qwen4Limits single;
  single.max_tokens = total;
  single.max_step_tokens = options.step_tokens;
  print_memory(loaded->weights->used(),
               cookillm::Qwen4Session::memory_bytes(*loaded->backend, loaded->model, single),
               total);
  cookillm::Qwen4Limits limits;
  limits.max_seqs = 2;
  limits.max_tokens = total;
  limits.max_step_tokens = options.step_tokens;
  Result<cookillm::Qwen4Session> made =
      cookillm::Qwen4Session::create(*loaded->backend, loaded->model, limits);
  COOKILLM_RETURN_IF_ERROR(made.status());
  cookillm::Qwen4Session session = std::move(made).value();
  return score(session, static_cast<std::size_t>(loaded->model.vocab()), loaded->load_seconds,
               options);
}

// A model directory in the Hugging Face layout.
Status run_model_dir(const cookillm::score::Options& options) {
  std::unique_ptr<cookillm::apps::LoadedModel> loaded;
  COOKILLM_ASSIGN_OR_RETURN(loaded,
                            cookillm::apps::load_model_dir(options.model_dir, options.device));
  const cookillm::Model& model = loaded->model;
  const auto total = static_cast<int>(options.ids.size());
  // What one sequence of this length needs, which is what serving it alone would take.
  cookillm::GeneratorLimits single;
  single.max_tokens = total;
  print_memory(loaded->weights->used(), cookillm::Generator::memory_bytes(model, single), total);
  cookillm::GeneratorLimits limits;
  limits.max_seqs = 2;
  limits.max_tokens = total;
  Result<cookillm::Generator> made = cookillm::Generator::create(*loaded->backend, model, limits);
  COOKILLM_RETURN_IF_ERROR(made.status());
  cookillm::Generator generator = std::move(made).value();
  return score(generator, static_cast<std::size_t>(model.vocab()), loaded->load_seconds, options);
}

Status run(const cookillm::score::Options& options) {
  if (options.model_dir.ends_with(".gguf")) {
    return run_qwen4(options);
  }
  return run_model_dir(options);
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
