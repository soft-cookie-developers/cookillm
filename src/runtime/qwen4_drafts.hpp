#pragma once

// The multi-token prediction (MTP) side of a Qwen4Session: the block's attention cache, the trunk
// residual streams it reads, and the bookkeeping that keeps it one position behind each sequence.
//
// The block's row for the token at position p reads the trunk's streams h at p - 1. After every
// trunk step the session runs the block over the step's rows (follow), so the block's cache keeps
// up with the prompt and with plain steps. A speculative step goes:
//
//   draft    the block over (the sampled next token at p, h at p - 1), its pick for p + 1 read
//            back; an accepted draft of the step before rides along as its first row
//   check    the trunk over [next, draft] in one step, writing each row's recurrent state to
//            history() (Qwen4Session::verify)
//   settle   per sequence: kept, the draft's row waits for the next draft (the backlog) and h at
//            p + 1 is the new tail; dropped, the recurrent state goes back to the first row and h
//            at p is the tail
//
// Every call here queues work on the session's backend after the session has finished the step
// before, so the host vectors uploads read stay put until the backend is done with them.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "model/qwen4/model.hpp"
#include "model/qwen4/mtp.hpp"
#include "runtime/recording_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace cookillm {

struct Qwen4Limits;

class Qwen4Drafts {
public:
  // Device memory create() takes for `limits`, and the scratch the block's steps need.
  static std::size_t memory_bytes(const qwen4::Model& model, const Qwen4Limits& limits);
  static std::size_t scratch_bytes(const Backend& backend, const qwen4::Model& model,
                                   const qwen4::Mtp& mtp, const Qwen4Limits& limits);

  // The model and the block must outlive the result.
  static Result<Qwen4Drafts> create(Backend& backend, const qwen4::Model& model,
                                    const qwen4::Mtp& mtp, const Qwen4Limits& limits);

  // The first n rows of the trunk streams buffer, which a trunk step fills (enqueue_step).
  Result<TensorView> streams(std::int64_t n) const;
  const qwen4::StateHistory& history() const { return history_; }

  // A new sequence in `slot`: no h before its first token, nothing waiting.
  Status clear(int slot);

  // The block over the rows of the trunk step just queued, whose streams are in streams(): row i
  // with token tokens[i] of `slot`s[i] at positions[i]. Rows of one slot are adjacent and
  // consecutive. Each slot's waiting draft row, if any, goes first.
  Status follow(DeviceArena& scratch, std::span<const std::int32_t> tokens,
                std::span<const std::int32_t> slots, std::span<const std::int32_t> positions);

  // The block's pick for position positions[i] + 1 of each slot, after `next`[i] at
  // positions[i]. Waits for the backend.
  Result<std::vector<std::int32_t>> draft(DeviceArena& scratch, std::span<const int> slots,
                                          std::span<const std::int32_t> next,
                                          std::span<const std::int32_t> positions);

  // After a check step whose streams are in streams(): `slot`'s rows are `row` (its next token)
  // and row + 1 (the draft token `draft`, at `position`).
  Status settle(int slot, std::int64_t row, bool kept, std::int32_t draft, std::int32_t position);

private:
  // Where a block row's h comes from.
  struct Source {
    enum class Kind { kTail, kWaiting, kStreams } kind = Kind::kTail;
    std::int64_t index = 0; // the slot, or the streams row
  };
  struct Waiting {
    std::int32_t token = 0;
    std::int32_t position = 0;
  };

  Qwen4Drafts(Backend& backend, const qwen4::Model& model, const qwen4::Mtp& mtp, DeviceArena arena,
              std::size_t max_recordings)
      : backend_(&backend), model_(&model), mtp_(&mtp), arena_(std::move(arena)),
        recordings_(max_recordings) {}

  // The block over rows_ with h from sources_, the logits of `outputs` rows to logits_.
  Status run(DeviceArena& scratch, const std::vector<Source>& sources);
  // Appends `slot`'s waiting row, if any, and drops it.
  void take_waiting(int slot, std::vector<Source>& sources);
  Result<TensorView> row_of(const TensorView& rows, std::int64_t row) const;

  Backend* backend_;
  const qwen4::Model* model_;
  const qwen4::Mtp* mtp_;
  DeviceArena arena_;
  qwen4::AttentionCache cache_;
  qwen4::StateHistory history_;
  TensorView streams_;   // F32 [rows, width]: the trunk's
  TensorView h_;         // F32 [rows, width]: the block's input, then its output
  TensorView tails_;     // F32 [slots, width]: h at each slot's last position
  TensorView waiting_h_; // F32 [slots, width]: h before each slot's waiting row
  TensorView tokens_, slots_, positions_, outputs_; // I32 [rows]
  TensorView logits_;                               // F32 [slots, vocab]
  std::vector<std::optional<Waiting>> waiting_;
  // The block's inputs on the host, read by the uploads until the backend is done.
  std::vector<std::int32_t> host_tokens_, host_slots_, host_positions_, host_outputs_;
  RecordingCache<std::pair<std::pair<std::int64_t, std::int64_t>, std::vector<qwen4::Run>>>
      recordings_;
};

} // namespace cookillm
