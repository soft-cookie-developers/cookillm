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

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "model/qwen4/model.hpp"
#include "runtime/generation.hpp"
#include "runtime/recording_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace cookillm {

struct Qwen4Limits {
  int max_seqs = 1;        // sequences at once, each with its own cache slot
  int max_tokens = 2048;   // tokens per sequence, prompt included
  int max_step_tokens = 8; // tokens in one step, across its sequences; at least max_seqs
  qwen4::KvFormat kv = qwen4::KvFormat::kF16; // how the attention caches hold their values
  int max_recordings = 64; // step shapes kept recorded (runtime/recording_cache.hpp)
};

class Qwen4Session {
public:
  Qwen4Session(Qwen4Session&&) = default;
  Qwen4Session& operator=(Qwen4Session&&) = delete;
  // Waits for a step still running, whose inputs the session holds.
  ~Qwen4Session();

  // The cache and working memory for `limits`, on `backend`. The model must outlive the session.
  static Result<Qwen4Session> create(Backend& backend, const qwen4::Model& model,
                                     const Qwen4Limits& limits);

  // Bytes of device memory create() takes for `limits`.
  static std::size_t memory_bytes(const Backend& backend, const qwen4::Model& model,
                                  const Qwen4Limits& limits);

  // The largest step (runtime/step_tokens.hpp) for `limits`, whose max_step_tokens is ignored,
  // that keeps memory_bytes within `budget`. At most the window, at least max_seqs.
  static Result<int> fitting_step_tokens(const Backend& backend, const qwen4::Model& model,
                                         Qwen4Limits limits, std::size_t budget);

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

  // A step queued without waiting for it: its number, and the host inputs its uploads read.
  struct Pending {
    std::uint64_t index = 0;
    qwen4::HostStep host;
  };

  Qwen4Session(Backend& backend, const qwen4::Model& model, const Qwen4Limits& limits,
               DeviceArena cache_arena, DeviceArena io_arena, DeviceArena scratch,
               qwen4::Cache cache, qwen4::StepInputs inputs, TensorView logits)
      : backend_(&backend), model_(&model), limits_(limits), cache_arena_(std::move(cache_arena)),
        io_arena_(std::move(io_arena)), scratch_(std::move(scratch)), cache_(std::move(cache)),
        inputs_(inputs), logits_(logits),
        recordings_(static_cast<std::size_t>(std::max(limits.max_recordings, 0))),
        sequences_(static_cast<std::size_t>(limits.max_seqs)) {}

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
  // By the shape of the step's launches: its rows, its output rows and its long runs.
  RecordingCache<std::pair<std::pair<std::int64_t, std::int64_t>, std::vector<qwen4::Run>>>
      recordings_;
  std::vector<Sequence> sequences_;
  std::optional<Pending> pending_;
  std::uint64_t steps_ = 0; // steps taken so far
};

} // namespace cookillm
