#include "runtime/qwen4_session.hpp"

#include "core/allocator.hpp"

#include <string>

namespace cookillm {
namespace {

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "qwen4 session: " + what);
}

std::size_t logits_bytes(const qwen4::Model& model, const Qwen4Limits& limits) {
  const std::size_t bytes = static_cast<std::size_t>(limits.max_seqs) *
                            static_cast<std::size_t>(model.vocab()) * sizeof(float);
  return (bytes + kAllocationAlignment - 1) / kAllocationAlignment * kAllocationAlignment;
}

} // namespace

std::size_t Qwen4Session::memory_bytes(const qwen4::Model& model, const Qwen4Limits& limits) {
  return qwen4::cache_bytes(model.config, limits.max_seqs, limits.max_tokens) +
         qwen4::scratch_bytes(model.config, limits.max_seqs) + logits_bytes(model, limits);
}

Result<Qwen4Session> Qwen4Session::create(Backend& backend, const qwen4::Model& model,
                                          const Qwen4Limits& limits) {
  if (limits.max_seqs <= 0 || limits.max_tokens <= 0) {
    return invalid("limits must all be positive");
  }
  Result<DeviceArena> cache_arena = DeviceArena::create(
      backend.allocator(), qwen4::cache_bytes(model.config, limits.max_seqs, limits.max_tokens));
  COOKILLM_RETURN_IF_ERROR(cache_arena.status());
  qwen4::Cache cache;
  COOKILLM_ASSIGN_OR_RETURN(cache, qwen4::create_cache(backend, cache_arena.value(), model.config,
                                                       limits.max_seqs, limits.max_tokens));
  Result<DeviceArena> scratch =
      DeviceArena::create(backend.allocator(), qwen4::scratch_bytes(model.config, limits.max_seqs) +
                                                   logits_bytes(model, limits));
  COOKILLM_RETURN_IF_ERROR(scratch.status());
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());
  return Qwen4Session(backend, model, limits, std::move(cache_arena).value(),
                      std::move(scratch).value(), std::move(cache));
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
  if (seqs.size() != ids.size() || seqs.empty()) {
    return invalid("a step takes one token for each of one or more sequences");
  }
  std::vector<bool> seen(static_cast<std::size_t>(limits_.max_seqs), false);
  std::vector<qwen4::StepRow> rows;
  for (std::size_t i = 0; i < seqs.size(); ++i) {
    COOKILLM_RETURN_IF_ERROR(check(seqs[i]));
    const auto seq = static_cast<std::size_t>(seqs[i]);
    if (seen[seq]) {
      return invalid("sequence " + std::to_string(seqs[i]) + " appears twice in one step");
    }
    seen[seq] = true;
    const std::vector<std::int32_t>& tokens = sequences_[seq].tokens;
    if (static_cast<int>(tokens.size()) >= limits_.max_tokens) {
      return Status(StatusCode::kOutOfRange,
                    "qwen4 session: sequence " + std::to_string(seqs[i]) + " is full");
    }
    qwen4::StepRow row;
    row.token = ids[i];
    row.slot = seqs[i];
    row.position = static_cast<std::int32_t>(tokens.size());
    row.history = tokens;
    rows.push_back(row);
  }

  const auto n = static_cast<std::int64_t>(rows.size());
  const DeviceArena::Mark before = scratch_.mark();
  std::vector<float> logits(static_cast<std::size_t>(n * model_->vocab()));
  const Status status = [&]() -> Status {
    void* data = nullptr;
    COOKILLM_ASSIGN_OR_RETURN(data, scratch_.allocate(logits.size() * sizeof(float)));
    TensorView out;
    COOKILLM_ASSIGN_OR_RETURN(
        out,
        TensorView::contiguous(data, DType::kF32, Dims({n, model_->vocab()}), backend_->device()));
    COOKILLM_RETURN_IF_ERROR(qwen4::decode(*backend_, scratch_, out, rows, *model_, cache_));
    COOKILLM_RETURN_IF_ERROR(
        backend_->copy_to_host(logits.data(), data, logits.size() * sizeof(float)));
    return backend_->synchronize();
  }();
  COOKILLM_RETURN_IF_ERROR(scratch_.release_to(before));
  COOKILLM_RETURN_IF_ERROR(status);
  for (std::size_t i = 0; i < seqs.size(); ++i) {
    sequences_[static_cast<std::size_t>(seqs[i])].tokens.push_back(ids[i]);
  }
  return logits;
}

} // namespace cookillm
