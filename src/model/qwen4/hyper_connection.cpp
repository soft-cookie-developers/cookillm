#include "model/qwen4/hyper_connection.hpp"

#include "kernels/f32_norm.hpp"
#include "kernels/hyper_connection.hpp"

namespace cookillm::qwen4 {

Result<Mixer> load_mixer(Backend& backend, DeviceArena& arena, const GgufCheckpoint& checkpoint,
                         const std::string& prefix, const Config& config, bool injects) {
  const std::int64_t width = static_cast<std::int64_t>(config.hc) * config.hidden;
  Mixer m;
  m.injects = injects;
  COOKILLM_ASSIGN_OR_RETURN(m.norm, load_f32(backend, arena, checkpoint, prefix + "_norm.weight",
                                             Dims({config.hc, config.hidden})));
  const std::int64_t down_rows = config.hc_low_rank + (injects ? config.hc : 0);
  COOKILLM_ASSIGN_OR_RETURN(m.down,
                            load_matrix(backend, arena, checkpoint,
                                        prefix + (injects ? "_down_inject.weight" : "_down.weight"),
                                        down_rows, width));
  COOKILLM_ASSIGN_OR_RETURN(m.up, load_matrix(backend, arena, checkpoint, prefix + "_up.weight",
                                              width, config.hc_low_rank));
  return m;
}

Result<NormedStreams> allocate_normed(Backend& backend, DeviceArena& arena, std::int64_t n,
                                      const Config& config) {
  NormedStreams normed;
  COOKILLM_ASSIGN_OR_RETURN(
      normed.xn, allocate(backend, arena, DType::kF32, Dims({n, config.hc, config.hidden})));
  COOKILLM_ASSIGN_OR_RETURN(
      normed.xn_q8,
      allocate_q8(backend, arena, n, static_cast<std::int64_t>(config.hc) * config.hidden));
  return normed;
}

namespace {

// The down projection's q8_1 activations, written by the kernel that norms the streams.
TensorView down_activations(const NormedStreams& normed, const Mixer& mixer) {
  return mixer.down.quantized() ? normed.xn_q8 : TensorView();
}

} // namespace

Status norm_streams(Backend& backend, const NormedStreams& normed, const TensorView& streams,
                    const Mixer& mixer, const Config& config) {
  return rms_norm_f32(backend, normed.xn, streams, mixer.norm, config.rms_eps,
                      down_activations(normed, mixer));
}

Status combine_and_norm(Backend& backend, const NormedStreams& normed, const TensorView& streams,
                        const TensorView& block, const TensorView& inject, const Mixer& next,
                        const Config& config) {
  return hc_combine_norm(backend, streams, block, inject, normed.xn, next.norm, config.rms_eps,
                         down_activations(normed, next));
}

Status mix(Backend& backend, DeviceArena& scratch, const TensorView& mixed,
           const TensorView& mixed_q8, const TensorView& inject, const NormedStreams& normed,
           const Mixer& mixer, const Config& config) {
  const std::int64_t n = normed.xn.shape()[0];
  const std::int64_t width = static_cast<std::int64_t>(config.hc) * config.hidden;
  const DeviceArena::Mark before = scratch.mark();
  const Status status = [&]() -> Status {
    TensorView flat;
    COOKILLM_ASSIGN_OR_RETURN(flat, TensorView::contiguous(normed.xn.data(), DType::kF32,
                                                           Dims({n, width}), backend.device()));
    TensorView proj;
    COOKILLM_ASSIGN_OR_RETURN(proj,
                              allocate(backend, scratch, DType::kF32, Dims({n, mixer.down.rows})));
    COOKILLM_RETURN_IF_ERROR(
        linear(backend, scratch, proj, flat, mixer.down, down_activations(normed, mixer)));
    TensorView lo;
    COOKILLM_ASSIGN_OR_RETURN(
        lo, allocate(backend, scratch, DType::kF32, Dims({n, config.hc_low_rank})));
    TensorView lo_q8;
    if (mixer.up.quantized()) {
      COOKILLM_ASSIGN_OR_RETURN(lo_q8, allocate_q8(backend, scratch, n, config.hc_low_rank));
    }
    COOKILLM_RETURN_IF_ERROR(
        hc_low_rank(backend, lo, mixer.injects ? inject : TensorView(), proj, config.hc, lo_q8));
    TensorView gate;
    COOKILLM_ASSIGN_OR_RETURN(gate, allocate(backend, scratch, DType::kF32, normed.xn.shape()));
    TensorView gate_flat;
    COOKILLM_ASSIGN_OR_RETURN(
        gate_flat,
        TensorView::contiguous(gate.data(), DType::kF32, Dims({n, width}), backend.device()));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, gate_flat, lo, mixer.up, lo_q8));
    return hc_mix(backend, mixed, normed.xn, gate, mixed_q8);
  }();
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

} // namespace cookillm::qwen4
