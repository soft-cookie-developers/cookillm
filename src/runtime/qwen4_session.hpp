#pragma once

// Running a loaded Qwen4 model over sequences: each holds a cache slot, its position and the tokens
// it has taken, which the n-gram block hashes. A step takes up to max_step_tokens tokens, any
// number of them from one sequence, so a prompt is fed in runs of that many.
//
// The step's inputs and logits live in memory of their own, at the same addresses every step, and
// the scratch starts empty, so the device work of a step depends only on its numbers of rows and of
// output rows and its long runs (which shape the launches). Where the backend can record, a shape
// is recorded the second time it is seen and replayed after that, with at most max_recordings
// kept (runtime/recording_cache.hpp).
//
// With the checkpoint's multi-token prediction block (limits.mtp), the session also keeps the
// block's cache up with every step, and a sampling sequence can take a speculative step: draft()
// proposes its next token after the one it is about to take, verify() runs both through the trunk
// in one step, and settle() keeps the proposal or rolls the sequence back to the first of the two
// (runtime/qwen4_drafts.hpp).

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "model/qwen4/model.hpp"
#include "model/qwen4/mtp.hpp"
#include "runtime/generation.hpp"
#include "runtime/qwen4_drafts.hpp"
#include "runtime/recording_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace cookillm {

struct Qwen4Limits {
  int max_seqs = 1;        // sequences at once, each with its own cache slot
  int max_tokens = 2048;   // tokens per sequence, prompt included
  int max_step_tokens = 8; // tokens in one step, across its sequences; at least max_seqs
  qwen4::KvFormat kv = qwen4::KvFormat::kF16; // how the attention caches hold their values
  int max_recordings = 64; // step shapes kept recorded (runtime/recording_cache.hpp)
  // Speculative steps with the multi-token prediction block, one drafted token each; needs
  // max_step_tokens of at least twice max_seqs.
  bool mtp = false;
};

class Qwen4Session {
public:
  Qwen4Session(Qwen4Session&&) = default;
  Qwen4Session& operator=(Qwen4Session&&) = delete;
  // Waits for a step still running, whose inputs the session holds.
  ~Qwen4Session();

  // The cache and working memory for `limits`, on `backend`. The model, and the block when given,
  // must outlive the session. limits.mtp needs the block.
  static Result<Qwen4Session> create(Backend& backend, const qwen4::Model& model,
                                     const Qwen4Limits& limits, const qwen4::Mtp* mtp = nullptr);

  // Bytes of device memory create() takes for `limits`, with `mtp` as create() takes it.
  static Result<std::size_t> memory_bytes(const Backend& backend, const qwen4::Model& model,
                                          const Qwen4Limits& limits,
                                          const qwen4::Mtp* mtp = nullptr);

  // The largest step (runtime/step_tokens.hpp) for `limits`, whose max_step_tokens is ignored,
  // that keeps memory_bytes within `budget`. At most the window, at least max_seqs (twice that
  // with limits.mtp).
  static Result<int> fitting_step_tokens(const Backend& backend, const qwen4::Model& model,
                                         Qwen4Limits limits, std::size_t budget,
                                         const qwen4::Mtp* mtp = nullptr);

  // Starts an empty sequence in a cleared slot and returns its id.
  Result<int> add_sequence();
  Status remove_sequence(int seq);

  // One step: each entry of `seqs` appends the matching token of `ids` to that sequence. Returns
  // the float32 logits of the entries `outputs` names, in increasing order: [outputs.size(),
  // vocab], row i for entry outputs[i]. A sequence's entries are adjacent, so that several of them
  // form a run of its next tokens, in order.
  //
  // A step with no outputs returns once its work is queued, so that the host prepares the next
  // step while the device runs this one. An error the device raises in it is reported by the next
  // step, naming the step it came from. Steps count from 0 over the session's life.
  Result<std::vector<float>> step(std::span<const int> seqs, std::span<const std::int32_t> ids,
                                  std::span<const int> outputs);

  // A step that returns the logits of every entry, [seqs.size(), vocab].
  Result<std::vector<float>> step(std::span<const int> seqs, std::span<const std::int32_t> ids);

  // Whether the session takes speculative steps (limits.mtp).
  bool drafts() const { return drafts_.has_value(); }

  // The block's guess at the token after next[i] for each sequence seqs[i] (distinct), which is
  // about to take next[i]. Waits for the device.
  Result<std::vector<std::int32_t>> draft(std::span<const int> seqs,
                                          std::span<const std::int32_t> next);

  // One step over [next[i], guess[i]] of each sequence seqs[i] (distinct): the logits of both rows
  // of each, [2 * seqs.size(), vocab], next's row first. Each sequence must then be settled before
  // any other step.
  Result<std::vector<float>> verify(std::span<const int> seqs, std::span<const std::int32_t> next,
                                    std::span<const std::int32_t> guess);

  // After verify(): `seq` takes its next token, and its guess too when `kept`. Not kept, its state
  // goes back to just after next, as if the guess had never run.
  Status settle(int seq, bool kept);

  // Whether `seq` has room for a speculative step: two more tokens.
  bool can_verify(int seq) const;

  // The most tokens one step takes.
  int max_step_tokens() const { return limits_.max_step_tokens; }

  // Feeds `prompt` to a new sequence in runs of max_step_tokens, then samples up to
  // max_new_tokens.
  // The sequence is removed before returning.
  Result<Generation> generate(std::span<const std::int32_t> prompt,
                              const GenerateOptions& options) {
    return generate_in(*this, prompt, options);
  }

private:
  struct Sequence {
    bool active = false;
    std::vector<std::int32_t> tokens;
  };

  // A sequence of the last verify() not yet settled: its rows and its two tokens.
  struct Unsettled {
    int seq = 0;
    std::int64_t row = 0;
    std::int32_t next = 0;
    std::int32_t guess = 0;
  };

  // A step queued without waiting for it: its number, and the host inputs its uploads read.
  struct Pending {
    std::uint64_t index = 0;
    qwen4::HostStep host;
  };

  Qwen4Session(Backend& backend, const qwen4::Model& model, const Qwen4Limits& limits,
               DeviceArena cache_arena, DeviceArena io_arena, DeviceArena scratch,
               qwen4::Cache cache, qwen4::StepInputs inputs, TensorView logits,
               std::optional<Qwen4Drafts> drafts)
      : backend_(&backend), model_(&model), limits_(limits), cache_arena_(std::move(cache_arena)),
        io_arena_(std::move(io_arena)), scratch_(std::move(scratch)), cache_(std::move(cache)),
        inputs_(inputs), logits_(logits),
        recordings_(static_cast<std::size_t>(std::max(limits.max_recordings, 0))),
        sequences_(static_cast<std::size_t>(limits.max_seqs)), drafts_(std::move(drafts)) {}

  // The rows of a step over `seqs` and `ids` (see step()), run on the device. A check step
  // (`checking`) writes the recurrent state of every row to the drafts' history and gives every
  // row's logits; it appends no tokens, settle() does.
  Result<std::vector<float>> run_step(std::span<const int> seqs, std::span<const std::int32_t> ids,
                                      std::span<const int> outputs, bool checking);
  Status check_settled() const;

  // The inputs of n rows with k output rows, and the logits of k rows.
  Result<qwen4::StepInputs> inputs_for(std::int64_t n, std::int64_t k) const;
  Result<TensorView> logits_for(std::int64_t k) const;

  Status check(int seq) const;

  // Waits for the pending step, if any, and reports its device error.
  Status finish_pending();

  // `synced`, the result of waiting for step `index`, with the step named if it failed.
  static Status device_failure(std::uint64_t index, const Status& synced);

  Backend* backend_;
  const qwen4::Model* model_;
  Qwen4Limits limits_;
  DeviceArena cache_arena_;
  DeviceArena io_arena_; // inputs_ and logits_
  DeviceArena scratch_;
  qwen4::Cache cache_;
  qwen4::StepInputs inputs_; // max_step_tokens rows
  TensorView logits_;        // F32 [max_step_tokens, vocab]
  // By the shape of the step's launches: its rows, its output rows, whether it checks drafts, and
  // its long runs.
  RecordingCache<std::pair<std::tuple<std::int64_t, std::int64_t, bool>, std::vector<qwen4::Run>>>
      recordings_;
  std::vector<Sequence> sequences_;
  std::optional<Qwen4Drafts> drafts_;
  std::vector<Unsettled> unsettled_;
  std::optional<Pending> pending_;
  std::uint64_t steps_ = 0; // steps taken so far
};

} // namespace cookillm
