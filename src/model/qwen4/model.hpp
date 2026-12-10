#pragma once

// The Qwen4 (qwen4exp) language model in decode, from a GGUF checkpoint, with float32 activations
// as llama.cpp's CUDA backend runs it: one new token per sequence per step.
//
//   streams = hc copies of embed(token)
//   per layer: [n-gram block at its layer], then for the token mixer (Gated DeltaNet or full
//              attention) and the mixture of experts in turn:
//              x = mix(streams); streams[s] += block(x) * 2 * sigmoid(inject[s])
//   logits  = output(mix(streams)) with the head mixer, which also serves as the final norm
//
// The multi-token prediction block the checkpoint carries is loaded apart (model/qwen4/mtp.hpp).

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/gguf_checkpoint.hpp"
#include "model/qwen4/attention.hpp"
#include "model/qwen4/config.hpp"
#include "model/qwen4/deltanet.hpp"
#include "model/qwen4/hyper_connection.hpp"
#include "model/qwen4/linear.hpp"
#include "model/qwen4/moe.hpp"
#include "model/qwen4/ngram.hpp"
#include "model/qwen4/step.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace cookillm::qwen4 {

struct Layer {
  bool recurrent = false;
  Mixer attn_mixer;
  Mixer ffn_mixer;
  DeltaNet deltanet;   // when recurrent
  Attention attention; // otherwise
  Moe moe;
};

struct Model {
  Config config;
  TensorView embed; // BF16 [vocab, hidden]
  std::vector<Layer> layers;
  std::optional<Ngram> ngram;
  Mixer head_mixer;
  Matrix output;

  std::int64_t vocab() const { return config.vocab; }
};

// Bytes of the `weights` arena load_model() fills from `checkpoint`.
Result<std::size_t> model_weight_bytes(const GgufCheckpoint& checkpoint, const Config& config);

// Loads the trunk, the n-gram block and the head. `on_layer` is told the count of layers loaded.
Result<Model> load_model(Backend& backend, DeviceArena& weights, const GgufCheckpoint& checkpoint,
                         const Config& config,
                         const std::function<void(int loaded, int total)>& on_layer = {});

// What the blocks keep between steps for `slots` sequences of up to `capacity` tokens each.
struct Cache {
  std::vector<std::optional<DeltaNetState>> deltanet;   // per layer, when recurrent
  std::vector<std::optional<AttentionCache>> attention; // per layer, otherwise
  std::optional<NgramState> ngram;
  std::int64_t slots = 0;
  std::int64_t capacity = 0;
};

std::size_t cache_bytes(const Config& config, std::int64_t slots, std::int64_t capacity,
                        KvFormat format);

Result<Cache> create_cache(Backend& backend, DeviceArena& arena, const Config& config,
                           std::int64_t slots, std::int64_t capacity, KvFormat format);

// Clears the state of `slot`, so a new sequence there starts from an empty history. Attention
// positions need no clearing: a sequence reads only what it wrote.
Status clear_slot(Backend& backend, const Cache& cache, std::int64_t slot);

// The recurrent state each row of a step left, for steps of up to `rows` rows: the DeltaNet and
// n-gram states a step that is given it (enqueue_step) writes just after each row, at the row's
// index. A step that checks speculative tokens keeps the state of the last one it accepts with
// restore_row(). Attention needs nothing kept: a later step writes over the rejected positions.
struct StateHistory {
  std::vector<std::optional<DeltaNetState>> deltanet; // per layer, when recurrent
  std::optional<NgramState> ngram;
  std::int64_t rows = 0;
};

std::size_t state_history_bytes(const Config& config, std::int64_t rows);

Result<StateHistory> create_state_history(Backend& backend, DeviceArena& arena,
                                          const Config& config, std::int64_t rows);

// Sets the recurrent state of `slot` to what row `row` of the last step that wrote `history` left:
// that step's later rows of the slot are as if never run.
Status restore_row(Backend& backend, const Cache& cache, const StateHistory& history,
                   std::int64_t slot, std::int64_t row);

// One row of a step: a sequence's new token, its slot and position, and the tokens before it in
// the sequence (oldest first; the n-gram hash reads the last few). Rows that share a slot are one
// run of that sequence's next tokens: adjacent, at consecutive positions, in order. A step gives
// the logits of the rows with `logits` set, which a prompt's rows but its last need not have.
struct StepRow {
  std::int32_t token = 0;
  std::int32_t slot = 0;
  std::int32_t position = 0;
  std::span<const std::int32_t> history;
  bool logits = true;
};

// A decode step in two parts. prepare_step() does the host's share: it checks the rows and
// gathers their n-gram embeddings from the mapped table. enqueue_step() then queues the device
// work, reading the step's inputs from device memory only, so the same call can be recorded once
// and replayed with new inputs (see Backend::record).

// The host values of a step's inputs, row by row.
struct HostStep {
  std::vector<std::int32_t> tokens;
  std::vector<std::int32_t> slots;
  std::vector<std::int32_t> positions;
  std::vector<float> ngram;          // F32 [n, ngram width]; empty without an n-gram block
  std::vector<Run> long_runs;        // the runs of at least kLongRunTokens rows, in order
  std::vector<std::int32_t> outputs; // the rows whose logits the step gives, in order
};

// The device copies of a step's inputs: tokens, slots and positions I32 [n], the n-gram
// embedding F32 [n, ngram width] (an empty view without an n-gram block), and the rows whose logits
// the step gives, I32 [k].
struct StepInputs {
  TensorView tokens;
  TensorView slots;
  TensorView positions;
  TensorView ngram;
  TensorView outputs;
};

Result<HostStep> prepare_step(std::span<const StepRow> rows, const Model& model,
                              const Cache& cache);

// Device views of step inputs for `n` rows taken from `arena`, and the bytes they take. Their
// outputs view holds n rows, the most a step can give.
Result<StepInputs> allocate_step_inputs(Backend& backend, DeviceArena& arena, const Config& config,
                                        std::int64_t n);
std::size_t step_input_bytes(const Config& config, std::int64_t n);

// Queues the copies of `host` into `inputs`, whose views must hold at least as many rows. `host`
// must stay unchanged until the backend has synchronized.
Status upload_step(Backend& backend, const HostStep& host, const StepInputs& inputs);

// The bytes of scratch enqueue_step() needs on `backend` for `n` rows over a cache of `capacity`
// positions.
std::size_t scratch_bytes(const Backend& backend, const Model& model, std::int64_t n,
                          std::int64_t capacity);

// Queues writing the step's tokens to `cache` and the logits of its output rows (F32 [k, vocab],
// row i for inputs.outputs[i]) to `logits`. With no output rows it gives no logits.
// `long_runs` are the step's runs of at least kLongRunTokens rows, as prepare_step found them; the
// launches depend on them and on k, so a recording of this call is valid for steps with the same
// ones and as many output rows.
// Intermediate memory comes from `scratch` and is given back before returning; at the same
// starting mark it is the same memory every time.
// `streams`, when given (F32 [n, hc * hidden]), holds the residual streams in place of scratch, so
// after the step it holds every row's streams after the last layer, before the head mixer: the h
// the multi-token prediction block reads (model/qwen4/mtp.hpp).
// `history`, when given, takes each row's recurrent state (StateHistory); the step then has at
// most history->rows rows and no long run.
Status enqueue_step(Backend& backend, DeviceArena& scratch, const TensorView& logits,
                    const StepInputs& inputs, std::span<const Run> long_runs, const Model& model,
                    const Cache& cache, const TensorView& streams = TensorView(),
                    const StateHistory* history = nullptr);

// prepare_step, upload_step and enqueue_step with inputs from `scratch`, then waits for the
// backend. `scratch` needs scratch_bytes plus step_input_bytes for the rows, and `logits` holds a
// row for each row of `rows` that asks for its logits.
Status decode(Backend& backend, DeviceArena& scratch, const TensorView& logits,
              std::span<const StepRow> rows, const Model& model, const Cache& cache);

} // namespace cookillm::qwen4
