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
// The multi-token prediction block the checkpoint carries is not loaded.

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

std::size_t cache_bytes(const Config& config, std::int64_t slots, std::int64_t capacity);

Result<Cache> create_cache(Backend& backend, DeviceArena& arena, const Config& config,
                           std::int64_t slots, std::int64_t capacity);

// Clears the state of `slot`, so a new sequence there starts from an empty history. Attention
// positions need no clearing: a sequence reads only what it wrote.
Status clear_slot(Backend& backend, const Cache& cache, std::int64_t slot);

// One row of a decode step: a sequence's new token, its slot and position, and the tokens before
// it in the sequence (oldest first; the n-gram hash reads the last few).
struct StepRow {
  std::int32_t token = 0;
  std::int32_t slot = 0;
  std::int32_t position = 0;
  std::span<const std::int32_t> history;
};

// The bytes of scratch decode() needs for `n` rows.
std::size_t scratch_bytes(const Config& config, std::int64_t n);

// logits (F32 [n, vocab]) for the rows' tokens, after writing them to `cache`. Intermediate memory
// comes from `scratch` and is given back.
Status decode(Backend& backend, DeviceArena& scratch, const TensorView& logits,
              std::span<const StepRow> rows, const Model& model, const Cache& cache);

} // namespace cookillm::qwen4
