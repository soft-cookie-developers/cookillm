#pragma once

// A hyper-connection mixer: collapses the residual streams of a token into the input of the next
// block and, for the mixers between blocks, the weights with which the block's output is added
// back to each stream. See kernels/hyper_connection.hpp for the arithmetic.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/gguf_checkpoint.hpp"
#include "model/qwen4/config.hpp"
#include "model/qwen4/linear.hpp"

#include <string>

namespace cookillm::qwen4 {

struct Mixer {
  TensorView norm; // F32 [hc, hidden]
  Matrix down;     // hc * hidden to low_rank, plus hc inject rows for a mixer between blocks
  Matrix up;       // low_rank to hc * hidden
  bool injects = false;
};

// Loads the mixer named `<prefix>_norm`, `<prefix>_down_inject` (or `<prefix>_down` when
// `injects` is false) and `<prefix>_up`, each with ".weight".
Result<Mixer> load_mixer(Backend& backend, DeviceArena& arena, const GgufCheckpoint& checkpoint,
                         const std::string& prefix, const Config& config, bool injects);

// mixed (F32 [n, hidden]) from the streams (F32 [n, hc, hidden]); inject (F32 [n, hc]) too when
// the mixer injects, otherwise pass an empty view. mixed_q8, when not empty, receives the q8_1 form
// of mixed (allocate_q8) for the products that read it. Intermediates come from `scratch` and are
// given back.
Status mix(Backend& backend, DeviceArena& scratch, const TensorView& mixed,
           const TensorView& mixed_q8, const TensorView& inject, const TensorView& streams,
           const Mixer& mixer, const Config& config);

} // namespace cookillm::qwen4
