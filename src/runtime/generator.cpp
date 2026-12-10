#include "runtime/generator.hpp"

#include "core/allocator.hpp"
#include "core/half.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <string>

namespace cookillm {
namespace {

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "generator: " + what);
}

std::size_t aligned(std::size_t bytes) {
  return (bytes + kAllocationAlignment - 1) / kAllocationAlignment * kAllocationAlignment;
}

std::int64_t max_blocks(const GeneratorLimits& limits) {
  return (limits.max_tokens + limits.block_size - 1) / limits.block_size;
}

// Scratch for one step beyond what model_decode needs: the step tensors and the logits.
std::size_t step_bytes(const Model& model, const GeneratorLimits& limits) {
  const auto seqs = static_cast<std::size_t>(limits.max_seqs);
  const auto table = static_cast<std::size_t>(max_blocks(limits));
  return aligned(seqs * 4) * 5 + aligned(seqs * table * 4) +
         aligned(seqs * static_cast<std::size_t>(model.vocab()) * 2);
}

// A copy of `values` in `scratch`, I32 of `shape`. `values` must stay valid until the backend has
// synchronized.
Result<TensorView> upload_i32(Backend& backend, DeviceArena& scratch,
                              const std::vector<std::int32_t>& values, Dims shape) {
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(data, scratch.allocate(values.size() * 4));
  COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(data, values.data(), values.size() * 4));
  return TensorView::contiguous(data, DType::kI32, shape, backend.device());
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

} // namespace

std::size_t Generator::memory_bytes(const Model& model, const GeneratorLimits& limits) {
  const std::int64_t blocks = limits.max_seqs * max_blocks(limits);
  return model_cache_bytes(model, limits.max_seqs, blocks, limits.block_size) +
         model_scratch_bytes(model, limits.max_seqs) + step_bytes(model, limits);
}

Result<Generator> Generator::create(Backend& backend, const Model& model,
                                    const GeneratorLimits& limits) {
  if (limits.max_seqs <= 0 || limits.max_tokens <= 0 || limits.block_size <= 0) {
    return invalid("limits must all be positive");
  }
  const std::int64_t table = max_blocks(limits);
  const std::int64_t blocks = limits.max_seqs * table;
  Result<DeviceArena> cache_arena = DeviceArena::create(
      backend.allocator(), model_cache_bytes(model, limits.max_seqs, blocks, limits.block_size));
  COOKILLM_RETURN_IF_ERROR(cache_arena.status());
  ModelCache cache;
  COOKILLM_ASSIGN_OR_RETURN(cache, create_model_cache(backend, cache_arena.value(), model,
                                                      limits.max_seqs, blocks, limits.block_size));
  Result<DeviceArena> scratch = DeviceArena::create(
      backend.allocator(), model_scratch_bytes(model, limits.max_seqs) + step_bytes(model, limits));
  COOKILLM_RETURN_IF_ERROR(scratch.status());
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());
  return Generator(backend, model, std::move(cache_arena).value(), std::move(scratch).value(),
                   std::move(cache),
                   SequenceTable(limits.max_seqs, blocks, limits.block_size, table));
}

Result<int> Generator::add_sequence() {
  int seq = 0;
  COOKILLM_ASSIGN_OR_RETURN(seq, sequences_.add());
  COOKILLM_RETURN_IF_ERROR(clear_sequence_state(*backend_, cache_, seq));
  return seq;
}

Status Generator::remove_sequence(int seq) {
  return sequences_.remove(seq);
}

Result<std::vector<float>> Generator::step(std::span<const int> seqs,
                                           std::span<const std::int32_t> ids) {
  if (seqs.empty() || seqs.size() != ids.size()) {
    return invalid("a step needs one id for each of at least one sequence");
  }
  StepTensors tensors;
  COOKILLM_ASSIGN_OR_RETURN(tensors, sequences_.step(seqs));
  const auto n = static_cast<std::int64_t>(seqs.size());
  const std::vector<std::int32_t> id_values(ids.begin(), ids.end());
  std::vector<std::uint16_t> logit_bits(static_cast<std::size_t>(n * model_->vocab()));

  const DeviceArena::Mark before = scratch_.mark();
  const Status status = [&]() -> Status {
    StepBatch batch;
    TensorView id_view;
    COOKILLM_ASSIGN_OR_RETURN(id_view, upload_i32(*backend_, scratch_, id_values, Dims({n})));
    COOKILLM_ASSIGN_OR_RETURN(batch.attention.positions,
                              upload_i32(*backend_, scratch_, tensors.positions, Dims({n, 3})));
    COOKILLM_ASSIGN_OR_RETURN(batch.attention.slots,
                              upload_i32(*backend_, scratch_, tensors.cache_slots, Dims({n})));
    COOKILLM_ASSIGN_OR_RETURN(
        batch.attention.block_tables,
        upload_i32(*backend_, scratch_, tensors.block_tables, Dims({n, sequences_.max_blocks()})));
    COOKILLM_ASSIGN_OR_RETURN(batch.attention.context_lens,
                              upload_i32(*backend_, scratch_, tensors.context_lens, Dims({n})));
    COOKILLM_ASSIGN_OR_RETURN(batch.state_slots,
                              upload_i32(*backend_, scratch_, tensors.state_slots, Dims({n})));
    void* logits_data = nullptr;
    COOKILLM_ASSIGN_OR_RETURN(logits_data, scratch_.allocate(logit_bits.size() * 2));
    TensorView logits;
    COOKILLM_ASSIGN_OR_RETURN(logits, TensorView::contiguous(logits_data, DType::kBF16,
                                                             Dims({n, model_->vocab()}),
                                                             backend_->device()));
    COOKILLM_RETURN_IF_ERROR(
        model_decode(*backend_, logits, id_view, *model_, cache_, batch, scratch_));
    COOKILLM_RETURN_IF_ERROR(
        backend_->copy_to_host(logit_bits.data(), logits_data, logit_bits.size() * 2));
    // The uploads above read the host vectors until here.
    return backend_->synchronize();
  }();
  COOKILLM_RETURN_IF_ERROR(scratch_.release_to(before));
  COOKILLM_RETURN_IF_ERROR(status);

  std::vector<float> logits(logit_bits.size());
  for (std::size_t i = 0; i < logits.size(); ++i) {
    logits[i] = bf16_bits_to_float(logit_bits[i]);
  }
  return logits;
}

Result<Generation> Generator::generate(std::span<const std::int32_t> prompt,
                                       const GenerateOptions& options) {
  if (prompt.empty()) {
    return invalid("the prompt is empty");
  }
  Result<Sampler> made = Sampler::create(options.sampling);
  COOKILLM_RETURN_IF_ERROR(made.status());
  Sampler sampler = std::move(made).value();
  int seq = 0;
  COOKILLM_ASSIGN_OR_RETURN(seq, add_sequence());
  const std::array<int, 1> seqs = {seq};

  Generation generation;
  const Status status = [&]() -> Status {
    auto start = std::chrono::steady_clock::now();
    std::vector<float> logits;
    for (const std::int32_t id : prompt) {
      COOKILLM_ASSIGN_OR_RETURN(logits, step(seqs, std::span<const std::int32_t>(&id, 1)));
    }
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
      COOKILLM_ASSIGN_OR_RETURN(logits, step(seqs, std::span<const std::int32_t>(&next, 1)));
      ++generation.decode_steps;
    }
    generation.decode_seconds = seconds_since(start);
    return Status::ok();
  }();
  COOKILLM_RETURN_IF_ERROR(remove_sequence(seq));
  COOKILLM_RETURN_IF_ERROR(status);
  return generation;
}

} // namespace cookillm
