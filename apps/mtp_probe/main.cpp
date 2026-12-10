// cookillm-mtp-probe: how often the multi-token prediction block's greedy draft is the token the
// trunk then chooses (issue #62). Decodes greedily with the trunk alone, so the text is exactly
// cookillm-generate's; at each step the block, given the token just chosen and the trunk's streams
// at the position before, drafts the token after it, which the next trunk step then confirms or
// not. The prompt runs as one step, so it is at most --max-prompt tokens.
//
// usage: cookillm-mtp-probe <first GGUF shard> <prompt ids file> <new tokens> [f16|q4_0]

#include "../common/loaded_qwen4.hpp"
#include "../common/token_ids.hpp"
#include "model/qwen4/model.hpp"
#include "model/qwen4/mtp.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {

using cookillm::DeviceArena;
using cookillm::Dims;
using cookillm::DType;
using cookillm::Result;
using cookillm::Status;
using cookillm::StatusCode;
using cookillm::TensorView;
namespace qwen4 = cookillm::qwen4;

std::int32_t argmax(const std::vector<float>& logits) {
  return static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

Status run(const std::string& gguf, const std::string& ids_path, int new_tokens,
           const std::string& kv_name) {
  std::vector<std::int32_t> prompt;
  COOKILLM_ASSIGN_OR_RETURN(prompt, cookillm::apps::read_token_ids(ids_path));
  qwen4::KvFormat kv;
  COOKILLM_ASSIGN_OR_RETURN(kv, cookillm::apps::parse_kv_format(kv_name));
  std::unique_ptr<cookillm::apps::LoadedQwen4> loaded;
  COOKILLM_ASSIGN_OR_RETURN(loaded,
                            cookillm::apps::load_qwen4(gguf, cookillm::apps::DeviceChoice::kCuda));
  cookillm::Backend& backend = *loaded->backend;
  const qwen4::Model& model = loaded->model;
  const qwen4::Config& config = model.config;

  Result<DeviceArena> mtp_arena =
      DeviceArena::create(backend.allocator(), qwen4::mtp_weight_bytes(loaded->checkpoint, config));
  COOKILLM_RETURN_IF_ERROR(mtp_arena.status());
  qwen4::Mtp mtp;
  COOKILLM_ASSIGN_OR_RETURN(
      mtp, qwen4::load_mtp(backend, mtp_arena.value(), loaded->checkpoint, config));
  std::fprintf(stderr, "MTP block: %.2f GiB\n",
               static_cast<double>(mtp_arena.value().used()) / (1 << 30));

  const auto n = static_cast<std::int64_t>(prompt.size());
  const std::int64_t capacity = n + new_tokens + 1;
  const std::int64_t width = static_cast<std::int64_t>(config.hc) * config.hidden;
  Result<DeviceArena> cache_arena = DeviceArena::create(
      backend.allocator(), qwen4::cache_bytes(config, 1, capacity, kv) +
                               qwen4::attention_cache_bytes(config, 1, capacity, kv));
  COOKILLM_RETURN_IF_ERROR(cache_arena.status());
  qwen4::Cache cache;
  COOKILLM_ASSIGN_OR_RETURN(
      cache, qwen4::create_cache(backend, cache_arena.value(), config, 1, capacity, kv));
  qwen4::AttentionCache mtp_cache;
  COOKILLM_ASSIGN_OR_RETURN(mtp_cache, qwen4::create_attention_cache(backend, cache_arena.value(),
                                                                     config, 1, capacity, kv));

  const std::size_t scratch_bytes = std::max(qwen4::scratch_bytes(backend, model, n, capacity),
                                             qwen4::mtp_scratch_bytes(backend, model, n, capacity));
  Result<DeviceArena> scratch = DeviceArena::create(backend.allocator(), scratch_bytes);
  COOKILLM_RETURN_IF_ERROR(scratch.status());
  const std::size_t io_bytes = qwen4::step_input_bytes(config, n) +
                               static_cast<std::size_t>(3 * n * width + 2 * model.vocab()) * 4 +
                               static_cast<std::size_t>(2 * n) * 4 + 16 * 256;
  Result<DeviceArena> io = DeviceArena::create(backend.allocator(), io_bytes);
  COOKILLM_RETURN_IF_ERROR(io.status());
  qwen4::StepInputs all;
  COOKILLM_ASSIGN_OR_RETURN(all, qwen4::allocate_step_inputs(backend, io.value(), config, n));
  TensorView streams_all, h_in_all, h_out_all, logits, mtp_logits, mtp_tokens_all, last_row;
  COOKILLM_ASSIGN_OR_RETURN(streams_all,
                            qwen4::allocate(backend, io.value(), DType::kF32, Dims({n, width})));
  COOKILLM_ASSIGN_OR_RETURN(h_in_all,
                            qwen4::allocate(backend, io.value(), DType::kF32, Dims({n, width})));
  COOKILLM_ASSIGN_OR_RETURN(h_out_all,
                            qwen4::allocate(backend, io.value(), DType::kF32, Dims({n, width})));
  COOKILLM_ASSIGN_OR_RETURN(
      logits, qwen4::allocate(backend, io.value(), DType::kF32, Dims({1, model.vocab()})));
  COOKILLM_ASSIGN_OR_RETURN(
      mtp_logits, qwen4::allocate(backend, io.value(), DType::kF32, Dims({1, model.vocab()})));
  COOKILLM_ASSIGN_OR_RETURN(mtp_tokens_all,
                            qwen4::allocate(backend, io.value(), DType::kI32, Dims({n})));
  COOKILLM_ASSIGN_OR_RETURN(last_row, qwen4::allocate(backend, io.value(), DType::kI32, Dims({1})));

  std::vector<std::int32_t> tokens = prompt;
  std::vector<float> host_logits(static_cast<std::size_t>(model.vocab()));
  std::vector<float> h_host(static_cast<std::size_t>(n * width));

  // One trunk step over rows [first, first + count) of `tokens`, the logits of its last row read
  // back, and its streams in streams_all.
  const auto trunk = [&](std::int64_t first, std::int64_t count) -> Result<std::int32_t> {
    std::vector<qwen4::StepRow> rows;
    for (std::int64_t i = 0; i < count; ++i) {
      qwen4::StepRow row;
      row.token = tokens[static_cast<std::size_t>(first + i)];
      row.slot = 0;
      row.position = static_cast<std::int32_t>(first + i);
      row.history =
          std::span<const std::int32_t>(tokens).first(static_cast<std::size_t>(first + i));
      row.logits = i + 1 == count;
      rows.push_back(row);
    }
    qwen4::HostStep host;
    COOKILLM_ASSIGN_OR_RETURN(host, qwen4::prepare_step(rows, model, cache));
    qwen4::StepInputs inputs;
    COOKILLM_ASSIGN_OR_RETURN(inputs.tokens, all.tokens.narrow(0, 0, count));
    COOKILLM_ASSIGN_OR_RETURN(inputs.slots, all.slots.narrow(0, 0, count));
    COOKILLM_ASSIGN_OR_RETURN(inputs.positions, all.positions.narrow(0, 0, count));
    COOKILLM_ASSIGN_OR_RETURN(inputs.outputs, all.outputs.narrow(0, 0, 1));
    if (all.ngram.rank() != 0) {
      COOKILLM_ASSIGN_OR_RETURN(inputs.ngram, all.ngram.narrow(0, 0, count));
    }
    TensorView streams;
    COOKILLM_ASSIGN_OR_RETURN(streams, streams_all.narrow(0, 0, count));
    COOKILLM_RETURN_IF_ERROR(qwen4::upload_step(backend, host, inputs));
    COOKILLM_RETURN_IF_ERROR(qwen4::enqueue_step(backend, scratch.value(), logits, inputs,
                                                 host.long_runs, model, cache, streams));
    COOKILLM_RETURN_IF_ERROR(backend.copy_to_host(host_logits.data(), logits.data(),
                                                  host_logits.size() * sizeof(float)));
    COOKILLM_RETURN_IF_ERROR(backend.synchronize());
    return argmax(host_logits);
  };

  // The block over `host_ids` at positions first.., h_in_all holding the h of each row's position
  // before; its greedy draft for the position after the last row.
  const auto draft = [&](std::int64_t first,
                         const std::vector<std::int32_t>& host_ids) -> Result<std::int32_t> {
    const auto count = static_cast<std::int64_t>(host_ids.size());
    TensorView ids, slots, positions, h_in, h_out;
    COOKILLM_ASSIGN_OR_RETURN(ids, mtp_tokens_all.narrow(0, 0, count));
    COOKILLM_ASSIGN_OR_RETURN(slots, all.slots.narrow(0, 0, count));
    COOKILLM_ASSIGN_OR_RETURN(positions, all.positions.narrow(0, 0, count));
    COOKILLM_ASSIGN_OR_RETURN(h_in, h_in_all.narrow(0, 0, count));
    COOKILLM_ASSIGN_OR_RETURN(h_out, h_out_all.narrow(0, 0, count));
    std::vector<std::int32_t> host_slots(static_cast<std::size_t>(count), 0);
    std::vector<std::int32_t> host_positions;
    for (std::int64_t i = 0; i < count; ++i) {
      host_positions.push_back(static_cast<std::int32_t>(first + i));
    }
    const std::int32_t last = static_cast<std::int32_t>(count - 1);
    COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(ids.data(), host_ids.data(), count * 4));
    COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(slots.data(), host_slots.data(), count * 4));
    COOKILLM_RETURN_IF_ERROR(
        backend.copy_to_device(positions.data(), host_positions.data(), count * 4));
    COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(last_row.data(), &last, 4));
    const std::vector<qwen4::Run> runs = count >= qwen4::kLongRunTokens
                                             ? std::vector<qwen4::Run>{{0, count}}
                                             : std::vector<qwen4::Run>{};
    qwen4::Step step;
    step.n = count;
    step.slots = slots;
    step.positions = positions;
    step.long_runs = runs;
    COOKILLM_RETURN_IF_ERROR(qwen4::mtp_step(backend, scratch.value(), mtp_logits, h_out, ids, h_in,
                                             last_row, step, model, mtp, mtp_cache));
    COOKILLM_RETURN_IF_ERROR(backend.copy_to_host(host_logits.data(), mtp_logits.data(),
                                                  host_logits.size() * sizeof(float)));
    COOKILLM_RETURN_IF_ERROR(backend.synchronize());
    return argmax(host_logits);
  };

  // The prompt: the trunk over every row, then the block over every row with h shifted down one
  // position (zero before the first), which fills its cache and drafts the token after the next.
  std::int32_t next;
  COOKILLM_ASSIGN_OR_RETURN(next, trunk(0, n));
  COOKILLM_RETURN_IF_ERROR(
      backend.copy_to_host(h_host.data(), streams_all.data(), h_host.size() * sizeof(float)));
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());
  std::vector<float> shifted(static_cast<std::size_t>(n * width), 0.0f);
  std::copy(h_host.begin(), h_host.end() - width, shifted.begin() + width);
  std::vector<float> pending(h_host.end() - width, h_host.end()); // h at the last prompt position
  COOKILLM_RETURN_IF_ERROR(
      backend.copy_to_device(h_in_all.data(), shifted.data(), shifted.size() * sizeof(float)));
  std::int32_t drafted;
  COOKILLM_ASSIGN_OR_RETURN(drafted, draft(0, tokens));
  static_cast<void>(drafted); // a draft of the token after `next`, before `next` is known

  // At each position p the block drafts p + 1 from the trunk's h, then p + 2 from its own h and
  // its first draft: the second counts when both are what the trunk then chooses.
  int agreed = 0;
  int agreed_both = 0;
  int drafts = 0;
  std::int32_t second = -1;
  bool first_agreed = false;
  std::vector<float> own_h(static_cast<std::size_t>(width));
  std::vector<std::int32_t> generated;
  for (int step = 0; step < new_tokens; ++step) {
    tokens.push_back(next);
    generated.push_back(next);
    const auto position = static_cast<std::int64_t>(tokens.size()) - 1;
    // The block on (next, h before it) drafts the token after next.
    COOKILLM_RETURN_IF_ERROR(
        backend.copy_to_device(h_in_all.data(), pending.data(), pending.size() * sizeof(float)));
    // The step before drafted this position's token and the one after it.
    const bool chain = step > 0 && first_agreed;
    const std::int32_t chained = second;
    std::int32_t guess;
    COOKILLM_ASSIGN_OR_RETURN(guess, draft(position, {next}));
    COOKILLM_RETURN_IF_ERROR(
        backend.copy_to_host(own_h.data(), h_out_all.data(), own_h.size() * sizeof(float)));
    COOKILLM_RETURN_IF_ERROR(backend.synchronize());
    COOKILLM_RETURN_IF_ERROR(
        backend.copy_to_device(h_in_all.data(), own_h.data(), own_h.size() * sizeof(float)));
    COOKILLM_ASSIGN_OR_RETURN(second, draft(position + 1, {guess}));
    std::int32_t chosen;
    COOKILLM_ASSIGN_OR_RETURN(chosen, trunk(position, 1));
    COOKILLM_RETURN_IF_ERROR(
        backend.copy_to_host(pending.data(), streams_all.data(), pending.size() * sizeof(float)));
    COOKILLM_RETURN_IF_ERROR(backend.synchronize());
    ++drafts;
    agreed_both += chain && chained == chosen ? 1 : 0;
    first_agreed = guess == chosen;
    agreed += first_agreed ? 1 : 0;
    next = chosen;
    if (chosen == config.eos_token) {
      break;
    }
  }
  for (std::size_t i = 0; i < generated.size(); ++i) {
    std::printf(i == 0 ? "%d" : " %d", generated[i]);
  }
  std::printf("\n");
  std::fprintf(stderr, "MTP drafts the trunk chose: %d of %d (%.1f%%)\n", agreed, drafts,
               drafts > 0 ? 100.0 * agreed / drafts : 0.0);
  std::fprintf(stderr, "both of two chained drafts chosen: %d of %d (%.1f%%)\n", agreed_both,
               drafts - 1, drafts > 1 ? 100.0 * agreed_both / (drafts - 1) : 0.0);
  return Status::ok();
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: cookillm-mtp-probe <first GGUF shard> <prompt ids file> <new tokens> "
                 "[f16|q4_0]\n");
    return 2;
  }
  const Status status = run(argv[1], argv[2], std::atoi(argv[3]), argc > 4 ? argv[4] : "q4_0");
  if (!status.is_ok()) {
    std::fprintf(stderr, "cookillm-mtp-probe: %s\n", status.to_string().c_str());
    return 1;
  }
  return 0;
}
