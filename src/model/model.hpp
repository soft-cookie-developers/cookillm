#pragma once

// The Qwen3.5 language model in decode: embedding, decoder layers, final norm and lm_head, one new
// token per sequence per step, as vLLM computes it.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/checkpoint.hpp"
#include "io/model_config.hpp"
#include "kernels/int8_linear.hpp"
#include "model/decoder_layer.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace cookillm {

struct Model {
  TextConfig config;
  TensorView embed_table;  // I32 [vocab, hidden / 4], int8 packed as embed_int8 reads it
  TensorView embed_scales; // BF16 [vocab, hidden / embed_group_size]
  int embed_group_size = 0;
  std::vector<DecoderLayer> layers;
  TensorView norm; // BF16 [hidden], applied as 1 + w
  Int8Linear lm_head;

  std::int64_t hidden() const { return config.hidden_size; }
  std::int64_t vocab() const { return lm_head.out_features; }
};

struct ModelLoadOptions {
  // How many decoder layers to load, from the first; negative loads all of them. Fewer layers give
  // a smaller model with the same wiring, for tests.
  int layers = -1;
  // Called after each decoder layer with the count loaded so far and the count to load.
  std::function<void(int loaded, int total)> on_layer;
};

// The bytes of a `weights` arena that holds the model load_model() loads on `backend` with
// `options`, and of the `staging` arena it passes tensors through.
struct ModelMemory {
  std::size_t weights = 0;
  std::size_t staging = 0;
};
Result<ModelMemory> model_memory(const Backend& backend, const ShardedCheckpoint& checkpoint,
                                 const TextConfig& config, const ModelLoadOptions& options);

Result<Model> load_model(Backend& backend, DeviceArena& weights, DeviceArena& staging,
                         const ShardedCheckpoint& checkpoint, const TextConfig& config,
                         const ModelLoadOptions& options);

// What every layer keeps between steps, for `slots` sequences and a paged attention cache of
// `blocks` blocks of `block_size` tokens shared among them.
struct ModelCache {
  std::vector<LayerCache> layers;
  std::int64_t slots = 0;
  std::int64_t blocks = 0;
  std::int64_t block_size = 0;
};

// The bytes of arena create_model_cache() takes.
std::size_t model_cache_bytes(const Model& model, std::int64_t slots, std::int64_t blocks,
                              std::int64_t block_size);

Result<ModelCache> create_model_cache(Backend& backend, DeviceArena& arena, const Model& model,
                                      std::int64_t slots, std::int64_t blocks,
                                      std::int64_t block_size);

// Zeroes the DeltaNet state of `slot` in every layer, so a new sequence in that slot starts from an
// empty history. Attention cache blocks need no clearing: a sequence reads only what it wrote.
Status clear_sequence_state(Backend& backend, const ModelCache& cache, std::int64_t slot);

// The final norm and lm_head: logits (BF16 [seqs, vocab]) from the last layer's output `hidden`
// and the residual (both BF16 [seqs, hidden]), which the norm adds. `hidden` holds the normed
// values afterwards and `residual` the final sum.
Status model_head(Backend& backend, const TensorView& logits, const TensorView& hidden,
                  const TensorView& residual, const Model& model);

// One decode step: logits (BF16 [seqs, vocab]) for the new tokens `ids` (I32 [seqs]), each at the
// position `batch` gives its sequence, after writing them to `cache`. Intermediate memory comes
// from `scratch` and is given back before returning.
Status model_decode(Backend& backend, const TensorView& logits, const TensorView& ids,
                    const Model& model, const ModelCache& cache, const StepBatch& batch,
                    DeviceArena& scratch);

// The bytes of scratch model_decode() needs for `seqs` sequences.
std::size_t model_scratch_bytes(const Model& model, std::int64_t seqs);

} // namespace cookillm
