#pragma once

// A Gated DeltaNet (linear attention) block of Qwen4 in decode, as llama.cpp's qwen4exp graph
// computes it:
//
//   qkv, z   = attn_qkv_gate(x)                      one product, qkv rows then z rows
//   beta, a  = ssm_beta_alpha(x)                     beta rows then alpha rows
//   conv     = silu(causal conv of qkv over its history)
//   core     = gated delta rule of q, k, v, beta, a  recurrent state updated
//   out      = ssm_out(rms_norm(core) * ssm_norm * sigmoid(z)), per value head

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/gguf_checkpoint.hpp"
#include "model/qwen4/config.hpp"
#include "model/qwen4/linear.hpp"
#include "model/qwen4/step.hpp"

#include <cstdint>

namespace cookillm::qwen4 {

struct DeltaNet {
  Matrix qkvz;        // hidden to conv channels + value width
  Matrix beta_alpha;  // hidden to 2 * value heads
  TensorView conv;    // F32 [conv channels, conv kernel]
  TensorView dt_bias; // F32 [value heads]
  TensorView a;       // F32 [value heads], -exp(A_log)
  TensorView norm;    // F32 [delta head dim]
  Matrix out;         // value width to hidden
};

// Per sequence slot: the convolution history and the recurrent state.
struct DeltaNetState {
  TensorView conv;      // F32 [slots, conv channels, conv kernel - 1]
  TensorView recurrent; // F32 [slots, value heads, head dim, head dim]
};

Result<DeltaNet> load_deltanet(Backend& backend, DeviceArena& arena,
                               const GgufCheckpoint& checkpoint, int layer, const Config& config);

// Zeroed state for `slots` sequences, from `arena`.
Result<DeltaNetState> create_deltanet_state(Backend& backend, DeviceArena& arena,
                                            const Config& config, std::int64_t slots);

// Bytes create_deltanet_state takes from its arena, alignment included.
std::size_t deltanet_state_bytes(const Config& config, std::int64_t slots);

// out (F32 [n, hidden]) = the block applied to x (F32 [n, hidden]); `q8` is x's q8_1 form.
Status deltanet_decode(Backend& backend, DeviceArena& scratch, const TensorView& out,
                       const TensorView& x, const TensorView& q8, const DeltaNet& layer,
                       const DeltaNetState& state, const Step& step, const Config& config);

} // namespace cookillm::qwen4
