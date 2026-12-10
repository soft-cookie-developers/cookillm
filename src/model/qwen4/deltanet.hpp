#pragma once

// A Gated DeltaNet (linear attention) block of Qwen4 over a step's rows, as llama.cpp's qwen4exp
// graph computes it:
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
  Matrix qkvz;          // hidden to conv channels + value width
  Matrix beta_alpha;    // hidden to 2 * value heads
  TensorView conv;      // F32 [conv channels, conv kernel]
  TensorView dt_bias;   // F32 [value heads]
  TensorView a;         // F32 [value heads], -exp(A_log)
  TensorView norm;      // F32 [delta head dim]
  Matrix out;           // value width to hidden
  bool chunked = false; // the backend runs llama.cpp's chunked rule for these heads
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

// The most scratch deltanet_decode holds at once for a step of n rows, any of them in a long run.
std::size_t deltanet_scratch_bytes(const Backend& backend, const DeltaNet& layer, std::int64_t n,
                                   const Config& config);

// out (F32 [n, hidden]) = the block applied to x (F32 [n, hidden]); `q8` is x's q8_1 form. The
// step's long runs take the chunked rule where layer.chunked, its other rows the rule token by
// token. `after`, when given (a state of at least n slots), takes each row's slot state just
// after that row, in its slot of the same index; then every row takes the rule token by token.
Status deltanet_decode(Backend& backend, DeviceArena& scratch, const TensorView& out,
                       const TensorView& x, const TensorView& q8, const DeltaNet& layer,
                       const DeltaNetState& state, const Step& step, const Config& config,
                       const DeltaNetState* after = nullptr);

} // namespace cookillm::qwen4
