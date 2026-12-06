#pragma once

// A Gated DeltaNet (linear attention) layer of Qwen3.5 in decode: one new token per sequence,
// carrying a short convolution history and a recurrent state per sequence, with vLLM's rounding.
//
//   qkv, z, a, b = in_proj_qkv(x), in_proj_z(x), in_proj_a(x), in_proj_b(x)
//   conv         = silu(causal conv of qkv over its history)       conv state <- qkv
//   core         = gated delta rule of q, k, v, a, b               recurrent state updated
//   normed       = rms_norm_gated(core, z) per value head
//   out          = out_proj(normed)

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/checkpoint.hpp"
#include "io/model_config.hpp"
#include "kernels/linear.hpp"

#include <cstdint>
#include <string>

namespace cookillm {

struct GatedDeltaNet {
  Int4Linear
      in_proj_qkv;      // hidden to q, k (key_heads x key_dim each) and v (value_heads x value_dim)
  Int4Linear in_proj_z; // hidden to value_heads x value_dim
  Int4Linear out_proj;
  TensorView in_proj_a;   // BF16 [value_heads, hidden]
  TensorView in_proj_b;   // BF16 [value_heads, hidden]
  TensorView conv_weight; // BF16 [conv_channels, conv_width]
  TensorView a_log;       // BF16 [value_heads]
  TensorView dt_bias;     // BF16 [value_heads]
  TensorView norm;        // BF16 [value_dim], applied as weight, not 1 + weight
  std::int64_t key_heads = 0;
  std::int64_t value_heads = 0;
  std::int64_t key_dim = 0;
  std::int64_t value_dim = 0;
  float eps = 0.0f;

  std::int64_t conv_channels() const { return 2 * key_heads * key_dim + value_heads * value_dim; }
  std::int64_t value_width() const { return value_heads * value_dim; }
};

// The per-sequence state of one layer, one slot per sequence.
struct DeltaNetState {
  TensorView conv;      // BF16 [slots, conv_channels, conv_width - 1], newest input last
  TensorView recurrent; // F32 [slots, value_heads, value_dim, key_dim]
};

// Loads the layer under `prefix`, for example "model.language_model.layers.0.linear_attn", with
// the shapes of `config`. Weights stay in `weights`; checkpoint tensors pass through `staging`,
// which is given back.
Result<GatedDeltaNet> load_gated_deltanet(Backend& backend, DeviceArena& weights,
                                          DeviceArena& staging, const ShardedCheckpoint& checkpoint,
                                          const std::string& prefix, const TextConfig& config);

// Zeroed state for `slots` sequences, from `arena`: a new sequence starts with an empty history.
Result<DeltaNetState> create_deltanet_state(Backend& backend, DeviceArena& arena,
                                            const GatedDeltaNet& layer, std::int64_t slots);

// One decode step runs in five stages, which gated_deltanet_decode chains: project, convolve,
// recur, norm and output. Tests call them one at a time to check each against reference inputs.
// `slots` (I32 [tokens]) names each row's state slot; a negative slot marks padding.

struct DeltaNetProjections {
  TensorView qkv; // BF16 [tokens, conv_channels]
  TensorView z;   // BF16 [tokens, value_heads * value_dim]
  TensorView a;   // BF16 [tokens, value_heads]
  TensorView b;   // BF16 [tokens, value_heads]
};

// Projects in (BF16 [tokens, hidden]). The tensors live in `scratch`, which the caller gives back
// once the step is done.
Result<DeltaNetProjections> deltanet_project(Backend& backend, const TensorView& in,
                                             const GatedDeltaNet& layer, DeviceArena& scratch);

// conv (BF16 [tokens, conv_channels]) = silu of each channel's short convolution over its history
// and the new qkv; the history then keeps qkv.
Status deltanet_convolve(Backend& backend, const TensorView& conv, const TensorView& qkv,
                         const GatedDeltaNet& layer, const DeltaNetState& state,
                         const TensorView& slots);

// core (BF16 [tokens, value_heads, value_dim]) = one step of the gated delta rule on the
// convolved q, k and v, updating the recurrent state.
Status deltanet_recur(Backend& backend, const TensorView& core, const TensorView& conv,
                      const TensorView& a, const TensorView& b, const GatedDeltaNet& layer,
                      const DeltaNetState& state, const TensorView& slots);

// normed (BF16 [tokens, value_heads, value_dim]) = rms_norm_gated(core, z) per value head.
Status deltanet_norm(Backend& backend, const TensorView& normed, const TensorView& core,
                     const TensorView& z, const GatedDeltaNet& layer);

// out (BF16 [tokens, hidden]) = out_proj(normed), with normed viewed as [tokens, value width].
Status deltanet_output(Backend& backend, const TensorView& out, const TensorView& normed,
                       const GatedDeltaNet& layer, DeviceArena& scratch);

// out (BF16 [tokens, hidden]) = the layer applied to in (BF16 [tokens, hidden]), one new token
// per sequence, carrying each sequence's state in its slot. Intermediate memory comes from
// `scratch` and is given back before returning.
Status gated_deltanet_decode(Backend& backend, const TensorView& out, const TensorView& in,
                             const GatedDeltaNet& layer, const DeltaNetState& state,
                             const TensorView& slots, DeviceArena& scratch);

} // namespace cookillm
