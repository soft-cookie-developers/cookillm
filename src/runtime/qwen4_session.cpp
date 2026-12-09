#include "runtime/qwen4_session.hpp"

#include "core/allocator.hpp"
#include "runtime/step_tokens.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>

namespace cookillm {
namespace {

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "qwen4 session: " + what);
}

std::size_t logits_bytes(const qwen4::Model& model, const Qwen4Limits& limits) {
  const std::size_t bytes = static_cast<std::size_t>(limits.max_step_tokens) *
                            static_cast<std::size_t>(model.vocab()) * sizeof(float);
  return (bytes + kAllocationAlignment - 1) / kAllocationAlignment * kAllocationAlignment;
}

// The step inputs and the logits, for max_step_tokens rows.
std::size_t io_bytes(const qwen4::Model& model, const Qwen4Limits& limits) {
  return qwen4::step_input_bytes(model.config, limits.max_step_tokens) +
         logits_bytes(model, limits);
}

// The first n rows of a contiguous tensor.
Result<TensorView> first_rows(const TensorView& view, std::int64_t n) {
  Dims shape = view.shape();
  shape[0] = n;
  return TensorView::contiguous(view.data(), view.dtype(), shape, view.device());
}

} // namespace

std::size_t Qwen4Session::memory_bytes(const Backend& backend, const qwen4::Model& model,
                                       const Qwen4Limits& limits) {
  return qwen4::cache_bytes(model.config, limits.max_seqs, limits.max_tokens, limits.kv) +
         qwen4::scratch_bytes(backend, model, limits.max_step_tokens, limits.max_tokens) +
         io_bytes(model, limits);
}

Result<int> Qwen4Session::fitting_step_tokens(const Backend& backend, const qwen4::Model& model,
                                              Qwen4Limits limits, std::size_t budget) {
  return largest_fitting_step(
      [&](int step) {
        limits.max_step_tokens = step;
        return memory_bytes(backend, model, limits);
      },
      budget, limits.max_seqs, std::max(limits.max_seqs, limits.max_tokens));
}

Result<Qwen4Session> Qwen4Session::create(Backend& backend, const qwen4::Model& model,
                                          const Qwen4Limits& limits) {
  if (limits.max_seqs <= 0 || limits.max_tokens <= 0 || limits.max_step_tokens <= 0) {
    return invalid("limits must all be positive");
  }
  if (limits.max_step_tokens < limits.max_seqs) {
    return invalid("a step must hold a token of every sequence: max_step_tokens " +
                   std::to_string(limits.max_step_tokens) + " is below max_seqs " +
                   std::to_string(limits.max_seqs));
  }
  Result<DeviceArena> cache_arena =
      DeviceArena::create(backend.allocator(), qwen4::cache_bytes(model.config, limits.max_seqs,
                                                                  limits.max_tokens, limits.kv));
  COOKILLM_RETURN_IF_ERROR(cache_arena.status());
  qwen4::Cache cache;
  COOKILLM_ASSIGN_OR_RETURN(cache,
                            qwen4::create_cache(backend, cache_arena.value(), model.config,
                                                limits.max_seqs, limits.max_tokens, limits.kv));
  Result<DeviceArena> io_arena = DeviceArena::create(backend.allocator(), io_bytes(model, limits));
  COOKILLM_RETURN_IF_ERROR(io_arena.status());
  qwen4::StepInputs inputs;
  COOKILLM_ASSIGN_OR_RETURN(
      inputs,
      qwen4::allocate_step_inputs(backend, io_arena.value(), model.config, limits.max_step_tokens));
  void* logits_data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(logits_data, io_arena.value().allocate(logits_bytes(model, limits)));
  TensorView logits;
  COOKILLM_ASSIGN_OR_RETURN(logits,
                            TensorView::contiguous(logits_data, DType::kF32,
                                                   Dims({limits.max_step_tokens, model.vocab()}),
                                                   backend.device()));
  Result<DeviceArena> scratch = DeviceArena::create(
      backend.allocator(),
      qwen4::scratch_bytes(backend, model, limits.max_step_tokens, limits.max_tokens));
  COOKILLM_RETURN_IF_ERROR(scratch.status());
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());
  return Qwen4Session(backend, model, limits, std::move(cache_arena).value(),
                      std::move(io_arena).value(), std::move(scratch).value(), std::move(cache),
                      inputs, logits);
}

Result<qwen4::StepInputs> Qwen4Session::inputs_for(std::int64_t n, std::int64_t k) const {
  qwen4::StepInputs rows;
  COOKILLM_ASSIGN_OR_RETURN(rows.outputs, first_rows(inputs_.outputs, k));
  COOKILLM_ASSIGN_OR_RETURN(rows.tokens, first_rows(inputs_.tokens, n));
  COOKILLM_ASSIGN_OR_RETURN(rows.slots, first_rows(inputs_.slots, n));
  COOKILLM_ASSIGN_OR_RETURN(rows.positions, first_rows(inputs_.positions, n));
  if (inputs_.ngram.rank() != 0) {
    COOKILLM_ASSIGN_OR_RETURN(rows.ngram, first_rows(inputs_.ngram, n));
  }
  return rows;
}

Result<TensorView> Qwen4Session::logits_for(std::int64_t k) const {
  return first_rows(logits_, k);
}

Qwen4Session::~Qwen4Session() {
  // The uploads of a step still running read its host inputs, which go with the session. Its error,
  // if any, has no caller left to report to.
  if (pending_.has_value()) {
    static_cast<void>(backend_->synchronize());
  }
}

Status Qwen4Session::finish_pending() {
  if (!pending_.has_value()) {
    return Status::ok();
  }
  const Status synced = backend_->synchronize();
  const std::uint64_t index = pending_->index;
  pending_.reset();
  return device_failure(index, synced);
}

Status Qwen4Session::device_failure(std::uint64_t index, const Status& synced) {
  if (synced.is_ok()) {
    return synced;
  }
  return Status(synced.code(), "qwen4 session: step " + std::to_string(index) +
                                   " failed on the device: " + synced.message());
}

Status Qwen4Session::check(int seq) const {
  if (seq < 0 || seq >= limits_.max_seqs || !sequences_[static_cast<std::size_t>(seq)].active) {
    return invalid("sequence " + std::to_string(seq) + " is not active");
  }
  return Status::ok();
}

Result<int> Qwen4Session::add_sequence() {
  for (int seq = 0; seq < limits_.max_seqs; ++seq) {
    Sequence& sequence = sequences_[static_cast<std::size_t>(seq)];
    if (!sequence.active) {
      COOKILLM_RETURN_IF_ERROR(qwen4::clear_slot(*backend_, cache_, seq));
      sequence.active = true;
      sequence.tokens.clear();
      return seq;
    }
  }
  return Status(StatusCode::kOutOfMemory, "qwen4 session: every sequence slot is taken");
}

Status Qwen4Session::remove_sequence(int seq) {
  COOKILLM_RETURN_IF_ERROR(check(seq));
  sequences_[static_cast<std::size_t>(seq)] = Sequence{};
  return Status::ok();
}

Result<std::vector<float>> Qwen4Session::step(std::span<const int> seqs,
                                              std::span<const std::int32_t> ids) {
  std::vector<int> every(seqs.size());
  for (std::size_t i = 0; i < every.size(); ++i) {
    every[i] = static_cast<int>(i);
  }
  return step(seqs, ids, every);
}

Result<std::vector<float>> Qwen4Session::step(std::span<const int> seqs,
                                              std::span<const std::int32_t> ids,
                                              std::span<const int> outputs) {
  if (seqs.size() != ids.size() || seqs.empty()) {
    return invalid("a step takes one or more tokens, each with its sequence");
  }
  if (static_cast<int>(seqs.size()) > limits_.max_step_tokens) {
    return invalid("a step of " + std::to_string(seqs.size()) + " tokens is over the " +
                   std::to_string(limits_.max_step_tokens) + " a step takes");
  }
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    if (outputs[i] < 0 || static_cast<std::size_t>(outputs[i]) >= seqs.size() ||
        (i > 0 && outputs[i] <= outputs[i - 1])) {
      return invalid("the output rows must be rows of the step, in increasing order");
    }
  }
  // Each run's tokens: the sequence's, then the run's. A row's history is the part of them before
  // its own token, so the run's rows share one copy.
  std::vector<std::vector<std::int32_t>> run_tokens;
  run_tokens.reserve(seqs.size());
  std::vector<bool> seen(static_cast<std::size_t>(limits_.max_seqs), false);
  std::vector<qwen4::StepRow> rows;
  std::size_t run_start = 0;
  for (std::size_t i = 0; i < seqs.size(); ++i) {
    COOKILLM_RETURN_IF_ERROR(check(seqs[i]));
    const auto seq = static_cast<std::size_t>(seqs[i]);
    const bool continues = i > 0 && seqs[i - 1] == seqs[i];
    if (seen[seq] && !continues) {
      return invalid("sequence " + std::to_string(seqs[i]) +
                     " has entries apart from each other in one step");
    }
    seen[seq] = true;
    if (!continues) {
      run_start = i;
      std::size_t end = i + 1;
      while (end < seqs.size() && seqs[end] == seqs[i]) {
        ++end;
      }
      std::vector<std::int32_t> tokens = sequences_[seq].tokens;
      tokens.insert(tokens.end(), ids.begin() + static_cast<std::ptrdiff_t>(i),
                    ids.begin() + static_cast<std::ptrdiff_t>(end));
      run_tokens.push_back(std::move(tokens));
    }
    const std::size_t position = sequences_[seq].tokens.size() + (i - run_start);
    if (static_cast<int>(position) >= limits_.max_tokens) {
      return Status(StatusCode::kOutOfRange,
                    "qwen4 session: sequence " + std::to_string(seqs[i]) + " is full");
    }
    qwen4::StepRow row;
    row.token = ids[i];
    row.slot = seqs[i];
    row.position = static_cast<std::int32_t>(position);
    row.history = std::span<const std::int32_t>(run_tokens.back()).first(position);
    row.logits = false;
    rows.push_back(row);
  }

  for (const int row : outputs) {
    rows[static_cast<std::size_t>(row)].logits = true;
  }

  const auto n = static_cast<std::int64_t>(rows.size());
  const auto k = static_cast<std::int64_t>(outputs.size());
  qwen4::HostStep host;
  COOKILLM_ASSIGN_OR_RETURN(host, qwen4::prepare_step(rows, *model_, cache_));
  // The host's share above ran while the device worked on the step before; it must be done before
  // this step's inputs replace that one's.
  COOKILLM_RETURN_IF_ERROR(finish_pending());
  const std::uint64_t index = steps_++;
  qwen4::StepInputs inputs;
  COOKILLM_ASSIGN_OR_RETURN(inputs, inputs_for(n, k));
  TensorView out;
  COOKILLM_ASSIGN_OR_RETURN(out, logits_for(k));
  const auto enqueue = [&]() -> Status {
    return qwen4::enqueue_step(*backend_, scratch_, out, inputs, host.long_runs, *model_, cache_);
  };
  std::vector<float> logits(static_cast<std::size_t>(k * model_->vocab()));
  const Status status = [&]() -> Status {
    COOKILLM_RETURN_IF_ERROR(qwen4::upload_step(*backend_, host, inputs));
    if (!backend_->can_record()) {
      COOKILLM_RETURN_IF_ERROR(enqueue());
    } else {
      std::unique_ptr<Recording>& recording = recordings_[{{n, k}, host.long_runs}];
      if (recording == nullptr) {
        COOKILLM_ASSIGN_OR_RETURN(recording, backend_->record(enqueue));
      }
      COOKILLM_RETURN_IF_ERROR(backend_->replay(*recording));
    }
    if (logits.empty()) {
      return Status::ok();
    }
    return backend_->copy_to_host(logits.data(), out.data(), logits.size() * sizeof(float));
  }();
  if (status.is_ok() && logits.empty()) {
    // Nothing to read back: the step runs on while the caller prepares the next one. `host` is
    // read by the uploads until the backend is done, so the session keeps it until then.
    pending_ = Pending{index, std::move(host)};
  } else {
    // `host` is read by the uploads until the backend is done.
    const Status synced = backend_->synchronize();
    COOKILLM_RETURN_IF_ERROR(status);
    COOKILLM_RETURN_IF_ERROR(device_failure(index, synced));
  }
  for (std::size_t i = 0; i < seqs.size(); ++i) {
    sequences_[static_cast<std::size_t>(seqs[i])].tokens.push_back(ids[i]);
  }
  return logits;
}

} // namespace cookillm
