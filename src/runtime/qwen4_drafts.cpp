#include "runtime/qwen4_drafts.hpp"

#include "core/allocator.hpp"
#include "model/qwen4/linear.hpp"
#include "runtime/qwen4_session.hpp"

#include <algorithm>
#include <string>

namespace cookillm {
namespace {

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "qwen4 drafts: " + what);
}

std::int64_t width(const qwen4::Config& config) {
  return static_cast<std::int64_t>(config.hc) * config.hidden;
}

// Rows of the block's steps: a trunk step's, each sequence's waiting row before them, or two per
// sequence when drafting.
std::int64_t block_rows(const Qwen4Limits& limits) {
  return std::max<std::int64_t>(limits.max_step_tokens + limits.max_seqs, 2 * limits.max_seqs);
}

std::size_t aligned(std::size_t bytes) {
  return (bytes + kAllocationAlignment - 1) / kAllocationAlignment * kAllocationAlignment;
}

} // namespace

std::size_t Qwen4Drafts::memory_bytes(const qwen4::Model& model, const Qwen4Limits& limits) {
  const qwen4::Config& config = model.config;
  const auto floats = [](std::int64_t count) {
    return aligned(static_cast<std::size_t>(count) * sizeof(float));
  };
  const std::int64_t rows = block_rows(limits);
  return qwen4::attention_cache_bytes(config, limits.max_seqs, limits.max_tokens, limits.kv) +
         qwen4::state_history_bytes(config, 2 * limits.max_seqs) +
         floats(limits.max_step_tokens * width(config)) + floats(rows * width(config)) +
         2 * floats(limits.max_seqs * width(config)) + 4 * floats(rows) +
         floats(limits.max_seqs * model.vocab()) + 8 * kAllocationAlignment;
}

std::size_t Qwen4Drafts::scratch_bytes(const Backend& backend, const qwen4::Model& model,
                                       const qwen4::Mtp& mtp, const Qwen4Limits& limits) {
  return qwen4::mtp_scratch_bytes(backend, model, mtp, block_rows(limits), limits.max_tokens);
}

Result<Qwen4Drafts> Qwen4Drafts::create(Backend& backend, const qwen4::Model& model,
                                        const qwen4::Mtp& mtp, const Qwen4Limits& limits) {
  if (limits.max_step_tokens < 2 * limits.max_seqs) {
    return invalid("a check step holds two tokens of every sequence: max_step_tokens " +
                   std::to_string(limits.max_step_tokens) + " is below twice max_seqs " +
                   std::to_string(limits.max_seqs));
  }
  const qwen4::Config& config = model.config;
  Result<DeviceArena> arena = DeviceArena::create(backend.allocator(), memory_bytes(model, limits));
  COOKILLM_RETURN_IF_ERROR(arena.status());
  Qwen4Drafts drafts(backend, model, mtp, std::move(arena).value(),
                     static_cast<std::size_t>(std::max(limits.max_recordings, 0)));
  DeviceArena& a = drafts.arena_;
  const std::int64_t rows = block_rows(limits);
  const std::int64_t w = width(config);
  COOKILLM_ASSIGN_OR_RETURN(drafts.cache_,
                            qwen4::create_attention_cache(backend, a, config, limits.max_seqs,
                                                          limits.max_tokens, limits.kv));
  COOKILLM_ASSIGN_OR_RETURN(drafts.history_,
                            qwen4::create_state_history(backend, a, config, 2 * limits.max_seqs));
  COOKILLM_ASSIGN_OR_RETURN(
      drafts.streams_, qwen4::allocate(backend, a, DType::kF32, Dims({limits.max_step_tokens, w})));
  COOKILLM_ASSIGN_OR_RETURN(drafts.h_, qwen4::allocate(backend, a, DType::kF32, Dims({rows, w})));
  COOKILLM_ASSIGN_OR_RETURN(drafts.tails_,
                            qwen4::allocate(backend, a, DType::kF32, Dims({limits.max_seqs, w})));
  COOKILLM_ASSIGN_OR_RETURN(drafts.waiting_h_,
                            qwen4::allocate(backend, a, DType::kF32, Dims({limits.max_seqs, w})));
  for (TensorView* view : {&drafts.tokens_, &drafts.slots_, &drafts.positions_, &drafts.outputs_}) {
    COOKILLM_ASSIGN_OR_RETURN(*view, qwen4::allocate(backend, a, DType::kI32, Dims({rows})));
  }
  COOKILLM_ASSIGN_OR_RETURN(
      drafts.logits_,
      qwen4::allocate(backend, a, DType::kF32, Dims({limits.max_seqs, model.vocab()})));
  drafts.waiting_.resize(static_cast<std::size_t>(limits.max_seqs));
  return drafts;
}

Result<TensorView> Qwen4Drafts::streams(std::int64_t n) const {
  return streams_.narrow(0, 0, n);
}

Result<TensorView> Qwen4Drafts::row_of(const TensorView& rows, std::int64_t row) const {
  return rows.narrow(0, row, 1);
}

Status Qwen4Drafts::clear(int slot) {
  waiting_[static_cast<std::size_t>(slot)].reset();
  TensorView tail;
  COOKILLM_ASSIGN_OR_RETURN(tail, row_of(tails_, slot));
  return backend_->fill_zero(tail.data(), tail.nbytes());
}

void Qwen4Drafts::take_waiting(int slot, std::vector<Source>& sources) {
  std::optional<Waiting>& waiting = waiting_[static_cast<std::size_t>(slot)];
  if (!waiting.has_value()) {
    return;
  }
  host_tokens_.push_back(waiting->token);
  host_slots_.push_back(slot);
  host_positions_.push_back(waiting->position);
  sources.push_back({Source::Kind::kWaiting, slot});
  waiting.reset();
}

Status Qwen4Drafts::follow(DeviceArena& scratch, std::span<const std::int32_t> tokens,
                           std::span<const std::int32_t> slots,
                           std::span<const std::int32_t> positions) {
  host_tokens_.clear();
  host_slots_.clear();
  host_positions_.clear();
  host_outputs_.clear();
  std::vector<Source> sources;
  // The rows of each run, h from the tail for the first and the trunk's row before for the rest.
  std::vector<std::pair<std::int32_t, std::int64_t>> run_ends; // slot, its last trunk row
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const std::int32_t slot = slots[i];
    const bool starts = i == 0 || slots[i - 1] != slot;
    if (starts) {
      take_waiting(slot, sources);
      sources.push_back({Source::Kind::kTail, slot});
    } else {
      sources.push_back({Source::Kind::kStreams, static_cast<std::int64_t>(i) - 1});
    }
    host_tokens_.push_back(tokens[i]);
    host_slots_.push_back(slot);
    host_positions_.push_back(positions[i]);
    if (i + 1 == tokens.size() || slots[i + 1] != slot) {
      run_ends.emplace_back(slot, static_cast<std::int64_t>(i));
    }
  }
  COOKILLM_RETURN_IF_ERROR(run(scratch, sources));
  // The block has read the tails; each run's last trunk row is its slot's tail now.
  for (const auto& [slot, row] : run_ends) {
    TensorView to, from;
    COOKILLM_ASSIGN_OR_RETURN(to, row_of(tails_, slot));
    COOKILLM_ASSIGN_OR_RETURN(from, row_of(streams_, row));
    COOKILLM_RETURN_IF_ERROR(backend_->copy_on_device(to.data(), from.data(), to.nbytes()));
  }
  return Status::ok();
}

Result<std::vector<std::int32_t>> Qwen4Drafts::draft(DeviceArena& scratch,
                                                     std::span<const int> slots,
                                                     std::span<const std::int32_t> next,
                                                     std::span<const std::int32_t> positions) {
  host_tokens_.clear();
  host_slots_.clear();
  host_positions_.clear();
  host_outputs_.clear();
  std::vector<Source> sources;
  for (std::size_t i = 0; i < slots.size(); ++i) {
    take_waiting(slots[i], sources);
    host_tokens_.push_back(next[i]);
    host_slots_.push_back(slots[i]);
    host_positions_.push_back(positions[i]);
    sources.push_back({Source::Kind::kTail, slots[i]});
    host_outputs_.push_back(static_cast<std::int32_t>(host_tokens_.size()) - 1);
  }
  COOKILLM_RETURN_IF_ERROR(run(scratch, sources));
  const std::int64_t vocab = model_->vocab();
  std::vector<float> logits(slots.size() * static_cast<std::size_t>(vocab));
  COOKILLM_RETURN_IF_ERROR(
      backend_->copy_to_host(logits.data(), logits_.data(), logits.size() * sizeof(float)));
  COOKILLM_RETURN_IF_ERROR(backend_->synchronize());
  std::vector<std::int32_t> picks;
  for (std::size_t i = 0; i < slots.size(); ++i) {
    const auto first = logits.begin() + static_cast<std::ptrdiff_t>(i * vocab);
    picks.push_back(static_cast<std::int32_t>(std::max_element(first, first + vocab) - first));
  }
  return picks;
}

Status Qwen4Drafts::settle(int slot, std::int64_t row, bool kept, std::int32_t draft,
                           std::int32_t position) {
  TensorView tail, h_next, h_draft;
  COOKILLM_ASSIGN_OR_RETURN(tail, row_of(tails_, slot));
  COOKILLM_ASSIGN_OR_RETURN(h_next, row_of(streams_, row));
  if (!kept) {
    return backend_->copy_on_device(tail.data(), h_next.data(), tail.nbytes());
  }
  // The draft's own block row reads h at the next token, and waits for the next draft.
  TensorView waiting_h;
  COOKILLM_ASSIGN_OR_RETURN(waiting_h, row_of(waiting_h_, slot));
  COOKILLM_RETURN_IF_ERROR(
      backend_->copy_on_device(waiting_h.data(), h_next.data(), waiting_h.nbytes()));
  waiting_[static_cast<std::size_t>(slot)] = Waiting{draft, position};
  COOKILLM_ASSIGN_OR_RETURN(h_draft, row_of(streams_, row + 1));
  return backend_->copy_on_device(tail.data(), h_draft.data(), tail.nbytes());
}

Status Qwen4Drafts::run(DeviceArena& scratch, const std::vector<Source>& sources) {
  const auto n = static_cast<std::int64_t>(host_tokens_.size());
  const auto k = static_cast<std::int64_t>(host_outputs_.size());
  if (n > h_.shape()[0]) {
    return invalid(std::to_string(n) + " rows, more than the " + std::to_string(h_.shape()[0]) +
                   " the block's step holds");
  }
  // h, one copy per stretch of rows from consecutive trunk rows.
  for (std::int64_t i = 0; i < n;) {
    const Source& source = sources[static_cast<std::size_t>(i)];
    std::int64_t count = 1;
    if (source.kind == Source::Kind::kStreams) {
      while (i + count < n &&
             sources[static_cast<std::size_t>(i + count)].kind == Source::Kind::kStreams &&
             sources[static_cast<std::size_t>(i + count)].index == source.index + count) {
        ++count;
      }
    }
    const TensorView& from = source.kind == Source::Kind::kTail      ? tails_
                             : source.kind == Source::Kind::kWaiting ? waiting_h_
                                                                     : streams_;
    TensorView to_rows, from_rows;
    COOKILLM_ASSIGN_OR_RETURN(to_rows, h_.narrow(0, i, count));
    COOKILLM_ASSIGN_OR_RETURN(from_rows, from.narrow(0, source.index, count));
    COOKILLM_RETURN_IF_ERROR(
        backend_->copy_on_device(to_rows.data(), from_rows.data(), to_rows.nbytes()));
    i += count;
  }
  const auto upload = [&](const TensorView& to, const std::vector<std::int32_t>& from) {
    return backend_->copy_to_device(to.data(), from.data(), from.size() * sizeof(std::int32_t));
  };
  COOKILLM_RETURN_IF_ERROR(upload(tokens_, host_tokens_));
  COOKILLM_RETURN_IF_ERROR(upload(slots_, host_slots_));
  COOKILLM_RETURN_IF_ERROR(upload(positions_, host_positions_));
  COOKILLM_RETURN_IF_ERROR(upload(outputs_, host_outputs_));
  const std::vector<qwen4::Run> long_runs = qwen4::find_long_runs(host_slots_);
  TensorView tokens, slots, positions, outputs, h, logits;
  COOKILLM_ASSIGN_OR_RETURN(tokens, tokens_.narrow(0, 0, n));
  COOKILLM_ASSIGN_OR_RETURN(slots, slots_.narrow(0, 0, n));
  COOKILLM_ASSIGN_OR_RETURN(positions, positions_.narrow(0, 0, n));
  COOKILLM_ASSIGN_OR_RETURN(outputs, outputs_.narrow(0, 0, k));
  COOKILLM_ASSIGN_OR_RETURN(h, h_.narrow(0, 0, n));
  COOKILLM_ASSIGN_OR_RETURN(logits, logits_.narrow(0, 0, k));
  qwen4::Step step;
  step.n = n;
  step.slots = slots;
  step.positions = positions;
  step.long_runs = long_runs;
  return recordings_.run(*backend_, {{n, k}, long_runs}, [&]() -> Status {
    return qwen4::mtp_step(*backend_, scratch, logits, h, tokens, h, outputs, step, *model_, *mtp_,
                           cache_);
  });
}

} // namespace cookillm
