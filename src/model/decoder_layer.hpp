#pragma once

// One decoder layer of Qwen3.5 in decode, as vLLM runs it, with the residual add fused into each
// norm:
//
//   x, residual = input_layernorm(in + residual)       residual <- the rounded sum
//   m           = mixer(x)                             Gated DeltaNet or full attention
//   x, residual = post_attention_layernorm(m + residual)
//   out         = mlp(x)                               added to the residual by the next norm

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/checkpoint.hpp"
#include "io/model_config.hpp"
#include "model/full_attention.hpp"
#include "model/gated_deltanet.hpp"
#include "model/mlp.hpp"

#include <cstdint>
#include <string>
#include <variant>

namespace cookillm {

struct DecoderLayer {
  TensorView input_norm; // BF16 [hidden], applied as 1 + w
  TensorView post_norm;  // BF16 [hidden], applied as 1 + w
  std::variant<GatedDeltaNet, FullAttention> mixer;
  Mlp mlp;
  float eps = 0.0f;
};

// What one layer keeps per sequence between steps: a DeltaNet state, or a paged attention cache.
using LayerCache = std::variant<DeltaNetState, KvCacheLayer>;

// The device tensors that describe one decode step of a batch, one new token per sequence.
struct StepBatch {
  DecodeBatch attention;  // positions, cache slots, block tables and context lengths
  TensorView state_slots; // I32 [seqs], each sequence's DeltaNet state slot; negative for padding
};

// The checkpoint prefix of layer `index`, "model.language_model.layers.<index>".
std::string decoder_layer_prefix(int index);

// Loads layer `index`, of the type `config` gives it. Weights stay in `weights`; checkpoint
// tensors pass through `staging`, which is given back.
Result<DecoderLayer> load_decoder_layer(Backend& backend, DeviceArena& weights,
                                        DeviceArena& staging, const ShardedCheckpoint& checkpoint,
                                        int index, const TextConfig& config);

// A zeroed cache for `layer` from `arena`: `slots` DeltaNet state slots, or `blocks` attention
// blocks of `block_size` tokens.
Result<LayerCache> create_layer_cache(Backend& backend, DeviceArena& arena,
                                      const DecoderLayer& layer, std::int64_t slots,
                                      std::int64_t blocks, std::int64_t block_size);

// Applies the layer to `in` (BF16 [seqs, hidden]), the previous layer's output, or the embeddings
// with a zero residual for the first layer. On return `residual` (BF16 [seqs, hidden]) has both of
// the layer's adds and `out` holds its MLP output, which the next norm adds. `in` holds the normed
// values afterwards; out must not overlap it. Intermediate memory comes from `scratch` and is given
// back before returning.
Status decoder_layer_decode(Backend& backend, const TensorView& out, const TensorView& residual,
                            const TensorView& in, const DecoderLayer& layer,
                            const LayerCache& cache, const StepBatch& batch, DeviceArena& scratch);

} // namespace cookillm
