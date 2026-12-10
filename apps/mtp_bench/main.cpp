// cookillm-mtp-bench: greedy decode with the trunk alone against greedy decode with the
// multi-token prediction block drafting one token per step (issue #62), on one prompt.
//
// Each speculative step runs the trunk over [the last chosen token, the block's draft]. The
// trunk's pick after the first row decides: equal to the draft, the step gives two tokens;
// otherwise one, and the recurrent state goes back to the first row (StateHistory). The block
// then catches up on the rows the trunk kept and drafts the next one.
//
// Both runs launch every kernel directly, without step recordings, so their ratio is the measure;
// the absolute speeds are below cookillm-generate's. The prompt runs as one step.
//
// usage: cookillm-mtp-bench <first GGUF shard> <prompt ids file> <new tokens> [f16|q4_0]

#include "../common/loaded_qwen4.hpp"
#include "../common/token_ids.hpp"
#include "model/qwen4/model.hpp"
#include "model/qwen4/mtp.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace {

using cookillm::Backend;
using cookillm::DeviceArena;
using cookillm::Dims;
using cookillm::DType;
using cookillm::Result;
using cookillm::Status;
using cookillm::TensorView;
namespace qwen4 = cookillm::qwen4;

constexpr std::int64_t kVerifyRows = 2;

std::int32_t argmax(const float* logits, std::int64_t vocab) {
  return static_cast<std::int32_t>(std::max_element(logits, logits + vocab) - logits);
}

// The device memory of one sequence's run: the trunk's and the block's caches, the state history
// of a verify step, and the step buffers.
class Runner {
public:
  static Result<std::unique_ptr<Runner>> create(Backend& backend, const qwen4::Model& model,
                                                const qwen4::Mtp& mtp, std::int64_t prompt,
                                                std::int64_t capacity, qwen4::KvFormat kv);

  // Clears the sequence and runs the prompt through the trunk and the block. Returns the trunk's
  // pick for the position after the prompt; `pending` holds the trunk's h at the prompt's last
  // position.
  Result<std::int32_t> start(const std::vector<std::int32_t>& prompt);

  // The trunk over `ids` at positions first.., each row's logits read back and argmaxed; each
  // row's h in streams rows. `keep_history` writes each row's recurrent state.
  Result<std::vector<std::int32_t>> trunk(const std::vector<std::int32_t>& context,
                                          std::int64_t first, std::int64_t count,
                                          bool keep_history);

  // The block over `ids` at positions first.., with `h` (host, count rows) the trunk's h at each
  // row's position before; its draft for the position after the last row.
  Result<std::int32_t> draft(std::int64_t first, const std::vector<std::int32_t>& ids,
                             const std::vector<float>& h);

  // Trunk h of streams row `row`, to the host.
  Result<std::vector<float>> h_row(std::int64_t row);

  // The trunk's recurrent state back to what row `row` of the last verify step left.
  Status keep_row(std::int32_t row);

private:
  Runner(Backend& backend, const qwen4::Model& model, const qwen4::Mtp& mtp)
      : backend_(backend), model_(model), mtp_(mtp) {}

  Backend& backend_;
  const qwen4::Model& model_;
  const qwen4::Mtp& mtp_;
  std::int64_t width_ = 0;
  std::optional<DeviceArena> cache_arena_;
  std::optional<DeviceArena> scratch_;
  std::optional<DeviceArena> io_;
  qwen4::Cache cache_;
  qwen4::AttentionCache mtp_cache_;
  qwen4::StateHistory history_;
  qwen4::StepInputs inputs_;
  TensorView streams_, h_in_, h_out_, logits_, mtp_logits_, mtp_ids_, mtp_slots_, mtp_positions_,
      last_row_;
  std::vector<float> host_logits_;
};

Result<std::unique_ptr<Runner>> Runner::create(Backend& backend, const qwen4::Model& model,
                                               const qwen4::Mtp& mtp, std::int64_t prompt,
                                               std::int64_t capacity, qwen4::KvFormat kv) {
  const qwen4::Config& config = model.config;
  std::unique_ptr<Runner> r(new Runner(backend, model, mtp));
  r->width_ = static_cast<std::int64_t>(config.hc) * config.hidden;
  const std::int64_t n = std::max(prompt, kVerifyRows);
  Result<DeviceArena> cache_arena = DeviceArena::create(
      backend.allocator(), qwen4::cache_bytes(config, 1, capacity, kv) +
                               qwen4::attention_cache_bytes(config, 1, capacity, kv) +
                               qwen4::state_history_bytes(config, kVerifyRows));
  COOKILLM_RETURN_IF_ERROR(cache_arena.status());
  r->cache_arena_.emplace(std::move(cache_arena).value());
  COOKILLM_ASSIGN_OR_RETURN(
      r->cache_, qwen4::create_cache(backend, *r->cache_arena_, config, 1, capacity, kv));
  COOKILLM_ASSIGN_OR_RETURN(r->mtp_cache_, qwen4::create_attention_cache(backend, *r->cache_arena_,
                                                                         config, 1, capacity, kv));
  COOKILLM_ASSIGN_OR_RETURN(
      r->history_, qwen4::create_state_history(backend, *r->cache_arena_, config, kVerifyRows));
  Result<DeviceArena> scratch = DeviceArena::create(
      backend.allocator(), std::max(qwen4::scratch_bytes(backend, model, n, capacity),
                                    qwen4::mtp_scratch_bytes(backend, model, mtp, n, capacity)));
  COOKILLM_RETURN_IF_ERROR(scratch.status());
  r->scratch_.emplace(std::move(scratch).value());
  const std::size_t io_bytes =
      qwen4::step_input_bytes(config, n) +
      static_cast<std::size_t>(3 * n * r->width_) * sizeof(float) +
      static_cast<std::size_t>(2 * kVerifyRows * model.vocab()) * sizeof(float) +
      static_cast<std::size_t>(3 * n + 2) * sizeof(std::int32_t) +
      16 * cookillm::kAllocationAlignment;
  Result<DeviceArena> io = DeviceArena::create(backend.allocator(), io_bytes);
  COOKILLM_RETURN_IF_ERROR(io.status());
  r->io_.emplace(std::move(io).value());
  DeviceArena& a = *r->io_;
  COOKILLM_ASSIGN_OR_RETURN(r->inputs_, qwen4::allocate_step_inputs(backend, a, config, n));
  const Dims rows({n, r->width_});
  COOKILLM_ASSIGN_OR_RETURN(r->streams_, qwen4::allocate(backend, a, DType::kF32, rows));
  COOKILLM_ASSIGN_OR_RETURN(r->h_in_, qwen4::allocate(backend, a, DType::kF32, rows));
  COOKILLM_ASSIGN_OR_RETURN(r->h_out_, qwen4::allocate(backend, a, DType::kF32, rows));
  COOKILLM_ASSIGN_OR_RETURN(
      r->logits_, qwen4::allocate(backend, a, DType::kF32, Dims({kVerifyRows, model.vocab()})));
  COOKILLM_ASSIGN_OR_RETURN(r->mtp_logits_,
                            qwen4::allocate(backend, a, DType::kF32, Dims({1, model.vocab()})));
  COOKILLM_ASSIGN_OR_RETURN(r->mtp_ids_, qwen4::allocate(backend, a, DType::kI32, Dims({n})));
  COOKILLM_ASSIGN_OR_RETURN(r->mtp_slots_, qwen4::allocate(backend, a, DType::kI32, Dims({n})));
  COOKILLM_ASSIGN_OR_RETURN(r->mtp_positions_, qwen4::allocate(backend, a, DType::kI32, Dims({n})));
  COOKILLM_ASSIGN_OR_RETURN(r->last_row_, qwen4::allocate(backend, a, DType::kI32, Dims({1})));
  const std::vector<std::int32_t> zeros(static_cast<std::size_t>(n), 0);
  COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(r->mtp_slots_.data(), zeros.data(),
                                                  zeros.size() * sizeof(std::int32_t)));
  r->host_logits_.resize(static_cast<std::size_t>(kVerifyRows * model.vocab()));
  COOKILLM_RETURN_IF_ERROR(backend.synchronize()); // `zeros` is read until then
  return r;
}

Result<std::vector<std::int32_t>> Runner::trunk(const std::vector<std::int32_t>& context,
                                                std::int64_t first, std::int64_t count,
                                                bool keep_history) {
  const bool prompt = count > kVerifyRows;
  std::vector<qwen4::StepRow> rows;
  for (std::int64_t i = 0; i < count; ++i) {
    qwen4::StepRow row;
    row.token = context[static_cast<std::size_t>(first + i)];
    row.slot = 0;
    row.position = static_cast<std::int32_t>(first + i);
    row.history = std::span<const std::int32_t>(context).first(static_cast<std::size_t>(first + i));
    row.logits = !prompt || i + 1 == count;
    rows.push_back(row);
  }
  const std::int64_t k = prompt ? 1 : count;
  qwen4::HostStep host;
  COOKILLM_ASSIGN_OR_RETURN(host, qwen4::prepare_step(rows, model_, cache_));
  qwen4::StepInputs inputs;
  COOKILLM_ASSIGN_OR_RETURN(inputs.tokens, inputs_.tokens.narrow(0, 0, count));
  COOKILLM_ASSIGN_OR_RETURN(inputs.slots, inputs_.slots.narrow(0, 0, count));
  COOKILLM_ASSIGN_OR_RETURN(inputs.positions, inputs_.positions.narrow(0, 0, count));
  COOKILLM_ASSIGN_OR_RETURN(inputs.outputs, inputs_.outputs.narrow(0, 0, k));
  if (inputs_.ngram.rank() != 0) {
    COOKILLM_ASSIGN_OR_RETURN(inputs.ngram, inputs_.ngram.narrow(0, 0, count));
  }
  TensorView streams, logits;
  COOKILLM_ASSIGN_OR_RETURN(streams, streams_.narrow(0, 0, count));
  COOKILLM_ASSIGN_OR_RETURN(logits, logits_.narrow(0, 0, k));
  COOKILLM_RETURN_IF_ERROR(qwen4::upload_step(backend_, host, inputs));
  COOKILLM_RETURN_IF_ERROR(qwen4::enqueue_step(backend_, *scratch_, logits, inputs, host.long_runs,
                                               model_, cache_, streams,
                                               keep_history ? &history_ : nullptr));
  const std::int64_t vocab = model_.vocab();
  COOKILLM_RETURN_IF_ERROR(backend_.copy_to_host(
      host_logits_.data(), logits.data(), static_cast<std::size_t>(k * vocab) * sizeof(float)));
  COOKILLM_RETURN_IF_ERROR(backend_.synchronize());
  std::vector<std::int32_t> picks;
  for (std::int64_t i = 0; i < k; ++i) {
    picks.push_back(argmax(host_logits_.data() + i * vocab, vocab));
  }
  return picks;
}

Result<std::int32_t> Runner::draft(std::int64_t first, const std::vector<std::int32_t>& ids,
                                   const std::vector<float>& h) {
  const auto count = static_cast<std::int64_t>(ids.size());
  TensorView tokens, slots, positions, h_in, h_out;
  COOKILLM_ASSIGN_OR_RETURN(tokens, mtp_ids_.narrow(0, 0, count));
  COOKILLM_ASSIGN_OR_RETURN(slots, mtp_slots_.narrow(0, 0, count));
  COOKILLM_ASSIGN_OR_RETURN(positions, mtp_positions_.narrow(0, 0, count));
  COOKILLM_ASSIGN_OR_RETURN(h_in, h_in_.narrow(0, 0, count));
  COOKILLM_ASSIGN_OR_RETURN(h_out, h_out_.narrow(0, 0, count));
  std::vector<std::int32_t> host_positions;
  for (std::int64_t i = 0; i < count; ++i) {
    host_positions.push_back(static_cast<std::int32_t>(first + i));
  }
  const auto last = static_cast<std::int32_t>(count - 1);
  COOKILLM_RETURN_IF_ERROR(
      backend_.copy_to_device(tokens.data(), ids.data(), ids.size() * sizeof(std::int32_t)));
  COOKILLM_RETURN_IF_ERROR(backend_.copy_to_device(positions.data(), host_positions.data(),
                                                   host_positions.size() * sizeof(std::int32_t)));
  COOKILLM_RETURN_IF_ERROR(backend_.copy_to_device(last_row_.data(), &last, sizeof(last)));
  COOKILLM_RETURN_IF_ERROR(
      backend_.copy_to_device(h_in.data(), h.data(), h.size() * sizeof(float)));
  const std::vector<qwen4::Run> runs = count >= qwen4::kLongRunTokens
                                           ? std::vector<qwen4::Run>{{0, count}}
                                           : std::vector<qwen4::Run>{};
  qwen4::Step step;
  step.n = count;
  step.slots = slots;
  step.positions = positions;
  step.long_runs = runs;
  COOKILLM_RETURN_IF_ERROR(qwen4::mtp_step(backend_, *scratch_, mtp_logits_, h_out, tokens, h_in,
                                           last_row_, step, model_, mtp_, mtp_cache_));
  const std::int64_t vocab = model_.vocab();
  COOKILLM_RETURN_IF_ERROR(backend_.copy_to_host(host_logits_.data(), mtp_logits_.data(),
                                                 static_cast<std::size_t>(vocab) * sizeof(float)));
  COOKILLM_RETURN_IF_ERROR(backend_.synchronize());
  return argmax(host_logits_.data(), vocab);
}

Result<std::vector<float>> Runner::h_row(std::int64_t row) {
  std::vector<float> h(static_cast<std::size_t>(width_));
  COOKILLM_RETURN_IF_ERROR(
      backend_.copy_to_host(h.data(), static_cast<const float*>(streams_.data()) + row * width_,
                            h.size() * sizeof(float)));
  COOKILLM_RETURN_IF_ERROR(backend_.synchronize());
  return h;
}

Status Runner::keep_row(std::int32_t row) {
  return qwen4::restore_row(backend_, cache_, history_, 0, row);
}

Result<std::int32_t> Runner::start(const std::vector<std::int32_t>& prompt) {
  COOKILLM_RETURN_IF_ERROR(qwen4::clear_slot(backend_, cache_, 0));
  const auto n = static_cast<std::int64_t>(prompt.size());
  std::vector<std::int32_t> picks;
  COOKILLM_ASSIGN_OR_RETURN(picks, trunk(prompt, 0, n, false));
  // The block over the prompt, each row with the trunk's h of the row before (zero for the first).
  std::vector<float> h(static_cast<std::size_t>(n * width_), 0.0f);
  COOKILLM_RETURN_IF_ERROR(
      backend_.copy_to_host(h.data() + width_, streams_.data(),
                            static_cast<std::size_t>((n - 1) * width_) * sizeof(float)));
  COOKILLM_RETURN_IF_ERROR(backend_.synchronize());
  std::int32_t unused;
  COOKILLM_ASSIGN_OR_RETURN(unused, draft(0, prompt, h));
  static_cast<void>(unused);
  return picks.front();
}

struct Outcome {
  std::vector<std::int32_t> tokens;
  double seconds = 0.0;
  double draft_seconds = 0.0;
  double verify_seconds = 0.0;
  int steps = 0;
  int accepted = 0;
};

double since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

Result<Outcome> plain(Runner& runner, const std::vector<std::int32_t>& prompt, int new_tokens) {
  Outcome out;
  std::vector<std::int32_t> context = prompt;
  std::int32_t next;
  COOKILLM_ASSIGN_OR_RETURN(next, runner.start(prompt));
  const auto start = std::chrono::steady_clock::now();
  while (static_cast<int>(out.tokens.size()) < new_tokens) {
    out.tokens.push_back(next);
    context.push_back(next);
    std::vector<std::int32_t> picks;
    COOKILLM_ASSIGN_OR_RETURN(
        picks, runner.trunk(context, static_cast<std::int64_t>(context.size()) - 1, 1, false));
    next = picks.front();
    ++out.steps;
  }
  out.seconds = since(start);
  return out;
}

Result<Outcome> speculative(Runner& runner, const std::vector<std::int32_t>& prompt,
                            int new_tokens) {
  Outcome out;
  std::vector<std::int32_t> context = prompt;
  std::int32_t next;
  COOKILLM_ASSIGN_OR_RETURN(next, runner.start(prompt));
  std::vector<float> h_before;
  COOKILLM_ASSIGN_OR_RETURN(h_before, runner.h_row(static_cast<std::int64_t>(prompt.size()) - 1));
  // The block's rows still to catch up on: tokens with the trunk's h of the position before.
  std::vector<std::int32_t> catch_ids = {next};
  std::vector<float> catch_h = h_before;
  const auto start = std::chrono::steady_clock::now();
  while (static_cast<int>(out.tokens.size()) < new_tokens) {
    const auto p = static_cast<std::int64_t>(context.size()); // next's position
    std::int32_t guess;
    auto t0 = std::chrono::steady_clock::now();
    COOKILLM_ASSIGN_OR_RETURN(
        guess,
        runner.draft(p - static_cast<std::int64_t>(catch_ids.size()) + 1, catch_ids, catch_h));
    out.draft_seconds += since(t0);
    t0 = std::chrono::steady_clock::now();
    out.tokens.push_back(next);
    context.push_back(next);
    context.push_back(guess);
    std::vector<std::int32_t> picks;
    COOKILLM_ASSIGN_OR_RETURN(picks, runner.trunk(context, p, kVerifyRows, true));
    context.pop_back();
    out.verify_seconds += since(t0);
    ++out.steps;
    std::vector<float> h_p;
    COOKILLM_ASSIGN_OR_RETURN(h_p, runner.h_row(0));
    if (picks[0] == guess) {
      ++out.accepted;
      out.tokens.push_back(guess);
      context.push_back(guess);
      std::vector<float> h_next;
      COOKILLM_ASSIGN_OR_RETURN(h_next, runner.h_row(1));
      next = picks[1];
      catch_ids = {guess, next};
      catch_h = h_p;
      catch_h.insert(catch_h.end(), h_next.begin(), h_next.end());
    } else {
      COOKILLM_RETURN_IF_ERROR(runner.keep_row(0));
      next = picks[0];
      catch_ids = {next};
      catch_h = h_p;
    }
  }
  out.seconds = since(start);
  out.tokens.resize(static_cast<std::size_t>(new_tokens));
  return out;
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
  Backend& backend = *loaded->backend;
  const qwen4::Config& config = loaded->model.config;
  Result<DeviceArena> mtp_arena =
      DeviceArena::create(backend.allocator(), qwen4::mtp_weight_bytes(loaded->checkpoint, config));
  COOKILLM_RETURN_IF_ERROR(mtp_arena.status());
  qwen4::Mtp mtp;
  COOKILLM_ASSIGN_OR_RETURN(
      mtp, qwen4::load_mtp(backend, mtp_arena.value(), loaded->checkpoint, config));
  std::unique_ptr<Runner> runner;
  COOKILLM_ASSIGN_OR_RETURN(
      runner,
      Runner::create(backend, loaded->model, mtp, static_cast<std::int64_t>(prompt.size()),
                     static_cast<std::int64_t>(prompt.size()) + new_tokens + kVerifyRows, kv));

  Outcome base, spec;
  COOKILLM_ASSIGN_OR_RETURN(base, plain(*runner, prompt, new_tokens));
  COOKILLM_ASSIGN_OR_RETURN(spec, speculative(*runner, prompt, new_tokens));
  std::size_t same = 0;
  while (same < base.tokens.size() && base.tokens[same] == spec.tokens[same]) {
    ++same;
  }
  std::fprintf(stderr, "trunk alone: %d tokens in %.3f s, %.1f tokens/s\n",
               static_cast<int>(base.tokens.size()), base.seconds,
               static_cast<double>(base.tokens.size()) / base.seconds);
  std::fprintf(stderr,
               "with MTP:    %d tokens in %.3f s, %.1f tokens/s; %d steps, %d of %d drafts "
               "accepted (%.1f%%)\n",
               static_cast<int>(spec.tokens.size()), spec.seconds,
               static_cast<double>(spec.tokens.size()) / spec.seconds, spec.steps, spec.accepted,
               spec.steps, 100.0 * spec.accepted / spec.steps);
  std::fprintf(stderr, "draft %.3f s, verify %.3f s, rest %.3f s\n", spec.draft_seconds,
               spec.verify_seconds, spec.seconds - spec.draft_seconds - spec.verify_seconds);
  std::fprintf(stderr, "speedup %.2fx; the two agree on the first %zu of %zu tokens\n",
               base.seconds / spec.seconds, same, base.tokens.size());
  for (std::size_t i = 0; i < spec.tokens.size(); ++i) {
    std::printf(i == 0 ? "%d" : " %d", spec.tokens[i]);
  }
  std::printf("\n");
  return Status::ok();
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: cookillm-mtp-bench <first GGUF shard> <prompt ids file> "
                         "<new tokens> [f16|q4_0]\n");
    return 2;
  }
  const Status status = run(argv[1], argv[2], std::atoi(argv[3]), argc > 4 ? argv[4] : "q4_0");
  if (!status.is_ok()) {
    std::fprintf(stderr, "cookillm-mtp-bench: %s\n", status.to_string().c_str());
    return 1;
  }
  return 0;
}
