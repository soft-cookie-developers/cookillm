#pragma once

// Generation from a prompt over any session with add_sequence(), remove_sequence() and step(): the
// prompt is fed as one decode step per token, then tokens are sampled one step at a time.

#include "core/status.hpp"
#include "runtime/sampler.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace cookillm {

struct GenerateOptions {
  int max_new_tokens = 64;
  SamplingParams sampling;
  // Generation ends after producing one of these; it is kept in the output.
  std::vector<std::int32_t> stop_ids;
  // Called with each new token as soon as it is chosen.
  std::function<void(std::int32_t)> on_token;
};

struct Generation {
  std::vector<std::int32_t> tokens; // the new tokens
  bool stopped = false;             // ended on a stop id rather than the token limit
  double prompt_seconds = 0.0;      // feeding the prompt, up to its last logits
  double decode_seconds = 0.0;      // every step after that
  int decode_steps = 0;
};

// Feeds `prompt` to a new sequence of `session` in runs of session.max_step_tokens(), then samples
// up to max_new_tokens. The sequence is removed before returning.
template <typename Session>
Result<Generation> generate_in(Session& session, std::span<const std::int32_t> prompt,
                               const GenerateOptions& options) {
  if (prompt.empty()) {
    return Status(StatusCode::kInvalidArgument, "generate: the prompt is empty");
  }
  Result<Sampler> made = Sampler::create(options.sampling);
  COOKILLM_RETURN_IF_ERROR(made.status());
  Sampler sampler = std::move(made).value();
  int seq = 0;
  COOKILLM_ASSIGN_OR_RETURN(seq, session.add_sequence());
  const std::array<int, 1> seqs = {seq};
  const auto seconds_since = [](std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  };

  Generation generation;
  const Status status = [&]() -> Status {
    auto start = std::chrono::steady_clock::now();
    std::vector<float> logits;
    const auto run = static_cast<std::size_t>(session.max_step_tokens());
    std::size_t last_run = 0;
    for (std::size_t at = 0; at < prompt.size(); at += run) {
      const std::span<const std::int32_t> ids =
          prompt.subspan(at, std::min(run, prompt.size() - at));
      const std::vector<int> run_seqs(ids.size(), seq);
      COOKILLM_ASSIGN_OR_RETURN(logits, session.step(run_seqs, ids));
      last_run = ids.size();
    }
    // The logits of the prompt's last token, which the first sampled token follows.
    const std::size_t vocab = logits.size() / last_run;
    logits.erase(logits.begin(), logits.end() - static_cast<std::ptrdiff_t>(vocab));
    generation.prompt_seconds = seconds_since(start);
    start = std::chrono::steady_clock::now();
    while (static_cast<int>(generation.tokens.size()) < options.max_new_tokens) {
      std::int32_t next = 0;
      COOKILLM_ASSIGN_OR_RETURN(next, sampler.sample(logits));
      generation.tokens.push_back(next);
      if (options.on_token) {
        options.on_token(next);
      }
      if (std::find(options.stop_ids.begin(), options.stop_ids.end(), next) !=
          options.stop_ids.end()) {
        generation.stopped = true;
        break;
      }
      if (static_cast<int>(generation.tokens.size()) == options.max_new_tokens) {
        break;
      }
      COOKILLM_ASSIGN_OR_RETURN(logits,
                                session.step(seqs, std::span<const std::int32_t>(&next, 1)));
      ++generation.decode_steps;
    }
    generation.decode_seconds = seconds_since(start);
    return Status::ok();
  }();
  COOKILLM_RETURN_IF_ERROR(session.remove_sequence(seq));
  COOKILLM_RETURN_IF_ERROR(status);
  return generation;
}

} // namespace cookillm
