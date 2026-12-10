#pragma once

// Serving several generations at once over one session: each holds a sequence of its own, and
// every step carries the next token of each generation that is sampling, then fills what is left
// of the step with the prompts still being read, oldest first. Requests beyond the session's
// sequences wait their turn. With a session that drafts, the sampling generations with room take a
// speculative step of their own first (runtime/generation.hpp), and the rest share a plain step.
//
// One thread calls run(); any thread may submit() or shutdown(). The callbacks of a job run on
// the run() thread.

#include "core/status.hpp"
#include "runtime/generation.hpp"
#include "runtime/sampler.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace cookillm {

// What the scheduler needs of a session (Qwen4Session, through SessionStepper).
class StepSession {
public:
  virtual ~StepSession() = default;
  virtual Result<int> add_sequence() = 0;
  virtual Status remove_sequence(int seq) = 0;
  // As Qwen4Session::step with outputs: the logits of the rows `outputs` names, in order.
  virtual Result<std::vector<float>> step(std::span<const int> seqs,
                                          std::span<const std::int32_t> ids,
                                          std::span<const int> outputs) = 0;
  virtual int max_step_tokens() const = 0;
  // Sequences at once, and tokens per sequence, prompt included.
  virtual int max_sequences() const = 0;
  virtual int max_tokens() const = 0;
  // Speculative steps, as Qwen4Session's; a session that takes none keeps these.
  virtual bool drafts() const { return false; }
  virtual bool can_verify(int /*seq*/) const { return false; }
  virtual Result<std::vector<std::int32_t>> draft(std::span<const int> /*seqs*/,
                                                  std::span<const std::int32_t> /*next*/) {
    return Status(StatusCode::kInvalidArgument, "this session takes no speculative steps");
  }
  virtual Result<std::vector<float>> verify(std::span<const int> /*seqs*/,
                                            std::span<const std::int32_t> /*next*/,
                                            std::span<const std::int32_t> /*guess*/) {
    return Status(StatusCode::kInvalidArgument, "this session takes no speculative steps");
  }
  virtual Status settle(int /*seq*/, bool /*kept*/) {
    return Status(StatusCode::kInvalidArgument, "this session takes no speculative steps");
  }
};

// A session with Qwen4Session's members as a StepSession. It must outlive the stepper.
template <typename Session> class SessionStepper final : public StepSession {
public:
  SessionStepper(Session& session, int max_sequences, int max_tokens)
      : session_(&session), max_sequences_(max_sequences), max_tokens_(max_tokens) {}
  Result<int> add_sequence() override { return session_->add_sequence(); }
  Status remove_sequence(int seq) override { return session_->remove_sequence(seq); }
  Result<std::vector<float>> step(std::span<const int> seqs, std::span<const std::int32_t> ids,
                                  std::span<const int> outputs) override {
    return session_->step(seqs, ids, outputs);
  }
  int max_step_tokens() const override { return session_->max_step_tokens(); }
  int max_sequences() const override { return max_sequences_; }
  int max_tokens() const override { return max_tokens_; }
  bool drafts() const override {
    if constexpr (DraftingSession<Session>) {
      return session_->drafts();
    }
    return false;
  }
  bool can_verify(int seq) const override {
    if constexpr (DraftingSession<Session>) {
      return session_->can_verify(seq);
    }
    return false;
  }
  Result<std::vector<std::int32_t>> draft(std::span<const int> seqs,
                                          std::span<const std::int32_t> next) override {
    if constexpr (DraftingSession<Session>) {
      return session_->draft(seqs, next);
    }
    return StepSession::draft(seqs, next);
  }
  Result<std::vector<float>> verify(std::span<const int> seqs, std::span<const std::int32_t> next,
                                    std::span<const std::int32_t> guess) override {
    if constexpr (DraftingSession<Session>) {
      return session_->verify(seqs, next, guess);
    }
    return StepSession::verify(seqs, next, guess);
  }
  Status settle(int seq, bool kept) override {
    if constexpr (DraftingSession<Session>) {
      return session_->settle(seq, kept);
    }
    return StepSession::settle(seq, kept);
  }

private:
  Session* session_;
  int max_sequences_;
  int max_tokens_;
};

enum class FinishReason {
  kStop,      // sampled a stop id, or on_token ended it
  kLength,    // reached max_new_tokens
  kCancelled, // the cancel flag was set
  kError,     // the status says why
};

struct BatchOutcome {
  Status status;
  FinishReason finish = FinishReason::kError;
  int prompt_tokens = 0;
  int new_tokens = 0;
  int drafts = 0;              // speculative steps
  int accepted = 0;            // of them, those whose guess was kept
  double queued_seconds = 0.0; // from submit() to its sequence starting
  double prompt_seconds = 0.0; // from then to its first token
  double decode_seconds = 0.0; // from its first token to its last
};

struct BatchJob {
  std::vector<std::int32_t> prompt;
  SamplingParams sampling;
  int max_new_tokens = 0;
  // The generation ends after producing one of these; on_token sees it first.
  std::vector<std::int32_t> stop_ids;
  // Each new token, as it is chosen. Returning false ends the generation (as a stop).
  std::function<bool(std::int32_t)> on_token;
  // Called once, last.
  std::function<void(const BatchOutcome&)> on_done;
  // Set from any thread to end the job at its next step, or before it starts.
  std::shared_ptr<std::atomic<bool>> cancel;
};

class BatchScheduler {
public:
  explicit BatchScheduler(StepSession& session);
  ~BatchScheduler();

  // Queues `job`. A prompt that is empty, or that with max_new_tokens passes the session's
  // max_tokens, or bad sampling parameters, end it at once with kInvalidArgument.
  void submit(BatchJob job);

  // Runs jobs until shutdown(), then ends those still queued or running as cancelled.
  void run();

  void shutdown();

  // Jobs queued or running.
  int pending() const;

private:
  struct Active;

  // One step over the active jobs; finished ones are removed.
  Status step();
  // The speculative step of the sampling jobs `jobs`, indices into active_.
  Status verify(const std::vector<std::size_t>& jobs,
                std::vector<std::pair<std::size_t, FinishReason>>& done);
  // `job` takes `token`; the reason it ends with it, if it does.
  std::optional<FinishReason> take(Active& job, std::int32_t token);
  void admit();
  void finish(std::size_t index, FinishReason reason, Status status);
  void fail_all(const Status& status);

  StepSession* session_;
  mutable std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<std::pair<BatchJob, double>> queue_; // with the time it was submitted
  bool stopping_ = false;
  std::vector<std::unique_ptr<Active>> active_; // in the order they started
  std::atomic<int> running_{0};
};

} // namespace cookillm
