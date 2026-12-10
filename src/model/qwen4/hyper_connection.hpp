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

// The streams normed as a mixer starts: xn (F32 [n, hc, hidden]) and xn_q8, room for its q8_1
// form (allocate_q8 of [n, hc * hidden]), which is written when the mixer's down projection is
// quantized.
struct NormedStreams {
  TensorView xn;
  TensorView xn_q8;
};

// Room in `arena` for the normed streams of n tokens.
Result<NormedStreams> allocate_normed(Backend& backend, DeviceArena& arena, std::int64_t n,
                                      const Config& config);

// Bytes allocate_normed takes from an arena for n tokens.
std::size_t normed_bytes(std::int64_t n, const Config& config);

// The norm with which `mixer` starts, of the streams (F32 [n, hc, hidden]).
Status norm_streams(Backend& backend, const NormedStreams& normed, const TensorView& streams,
                    const Mixer& mixer, const Config& config);

// streams[s] += block * 2 * sigmoid(inject[s]) after a block, and then the norm with which `next`,
// the mixer that reads the streams next, starts: hc_combine and norm_streams in one kernel.
Status combine_and_norm(Backend& backend, const NormedStreams& normed, const TensorView& streams,
                        const TensorView& block, const TensorView& inject, const Mixer& next,
                        const Config& config);

// mixed (F32 [n, hidden]) from the streams normed for this mixer; inject (F32 [n, hc]) too when
// the mixer injects, otherwise pass an empty view. mixed_q8, when not empty, receives the q8_1 form
// of mixed (allocate_q8) for the products that read it. Intermediates come from `scratch` and are
// given back.
Status mix(Backend& backend, DeviceArena& scratch, const TensorView& mixed,
           const TensorView& mixed_q8, const TensorView& inject, const NormedStreams& normed,
           const Mixer& mixer, const Config& config);

// The most scratch mix() holds at once for n tokens.
std::size_t mix_scratch_bytes(const Backend& backend, const Mixer& mixer, std::int64_t n,
                              const Config& config);

} // namespace cookillm::qwen4
