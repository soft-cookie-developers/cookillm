#pragma once

// Generation from a prompt over any session with add_sequence(), remove_sequence(), and step() with
// and without the rows whose logits to return: the prompt is fed in runs of the session's
// max_step_tokens(), then tokens are sampled one step at a time. A session that drafts (drafts(),
// draft(), verify(), settle(), can_verify(): Qwen4Session with its multi-token prediction block)
// takes speculative steps instead while there is room: each checks the next token and a guess at
// the one after, and gives one or two tokens. Greedy, the tokens are those of plain steps; sampled,
// they follow the same distribution (Sampler::sample_with_draft).

#include "core/status.hpp"
#include "runtime/sampler.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <concepts>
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
  int drafts = 0;   // speculative steps
  int accepted = 0; // of them, those whose guess was kept
};

template <typename Session>
concept DraftingSession =
    requires(Session& s, int seq, std::span<const int> seqs, std::span<const std::int32_t> ids) {
      { s.drafts() } -> std::convertible_to<bool>;
      s.draft(seqs, ids);
      s.verify(seqs, ids, ids);
      s.settle(seq, true);
      { s.can_verify(seq) } -> std::convertible_to<bool>;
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
    for (std::size_t at = 0; at < prompt.size(); at += run) {
      const std::span<const std::int32_t> ids =
          prompt.subspan(at, std::min(run, prompt.size() - at));
      const std::vector<int> run_seqs(ids.size(), seq);
      // Only the prompt's last token has logits wanted: the first sampled token follows it.
      std::vector<int> outputs;
      if (at + ids.size() == prompt.size()) {
        outputs.push_back(static_cast<int>(ids.size()) - 1);
      }
      COOKILLM_ASSIGN_OR_RETURN(logits, session.step(run_seqs, ids, outputs));
    }
    generation.prompt_seconds = seconds_since(start);
    start = std::chrono::steady_clock::now();
    // Takes `token`; true when generation ends with it.
    const auto take = [&](std::int32_t token) {
      generation.tokens.push_back(token);
      if (options.on_token) {
        options.on_token(token);
      }
      if (std::find(options.stop_ids.begin(), options.stop_ids.end(), token) !=
          options.stop_ids.end()) {
        generation.stopped = true;
        return true;
      }
      return static_cast<int>(generation.tokens.size()) == options.max_new_tokens;
    };
    std::int32_t next = 0;
    COOKILLM_ASSIGN_OR_RETURN(next, sampler.sample(logits));
    while (!take(next)) {
      bool drafting = false;
      if constexpr (DraftingSession<Session>) {
        drafting = session.drafts() && session.can_verify(seq);
      }
      if (!drafting) {
        COOKILLM_ASSIGN_OR_RETURN(logits,
                                  session.step(seqs, std::span<const std::int32_t>(&next, 1)));
        ++generation.decode_steps;
        COOKILLM_ASSIGN_OR_RETURN(next, sampler.sample(logits));
        continue;
      }
      if constexpr (DraftingSession<Session>) {
        const std::array<std::int32_t, 1> nexts = {next};
        std::vector<std::int32_t> guesses;
        COOKILLM_ASSIGN_OR_RETURN(guesses, session.draft(seqs, nexts));
        COOKILLM_ASSIGN_OR_RETURN(logits, session.verify(seqs, nexts, guesses));
        ++generation.decode_steps;
        ++generation.drafts;
        const std::size_t vocab = logits.size() / 2;
        const std::span<const float> rows(logits);
        std::int32_t after = 0;
        COOKILLM_ASSIGN_OR_RETURN(after,
                                  sampler.sample_with_draft(rows.first(vocab), guesses.front()));
        const bool kept = after == guesses.front();
        COOKILLM_RETURN_IF_ERROR(session.settle(seq, kept));
        if (!kept) {
          next = after;
          continue;
        }
        ++generation.accepted;
        if (take(after)) {
          break;
        }
        COOKILLM_ASSIGN_OR_RETURN(next, sampler.sample(rows.subspan(vocab, vocab)));
      }
    }
    generation.decode_seconds = seconds_since(start);
    return Status::ok();
  }();
  COOKILLM_RETURN_IF_ERROR(session.remove_sequence(seq));
  COOKILLM_RETURN_IF_ERROR(status);
  return generation;
}

} // namespace cookillm
