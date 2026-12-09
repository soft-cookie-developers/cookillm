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

Status mix(Backend& backend, DeviceArena& scratch, const TensorView& mixed,
           const TensorView& mixed_q8, const TensorView& inject, const TensorView& streams,
           const Mixer& mixer, const Config& config) {
  const std::int64_t n = streams.shape()[0];
  const std::int64_t width = static_cast<std::int64_t>(config.hc) * config.hidden;
  const DeviceArena::Mark before = scratch.mark();
  const Status status = [&]() -> Status {
    TensorView xn;
    COOKILLM_ASSIGN_OR_RETURN(xn, allocate(backend, scratch, DType::kF32, streams.shape()));
    // The products' q8_1 activations are written by the kernels that make the activations.
    TensorView xn_q8;
    if (mixer.down.quantized()) {
      COOKILLM_ASSIGN_OR_RETURN(xn_q8, allocate_q8(backend, scratch, n, width));
    }
    COOKILLM_RETURN_IF_ERROR(rms_norm_f32(backend, xn, streams, mixer.norm, config.rms_eps, xn_q8));
    TensorView flat;
    COOKILLM_ASSIGN_OR_RETURN(
        flat, TensorView::contiguous(xn.data(), DType::kF32, Dims({n, width}), backend.device()));
    TensorView proj;
    COOKILLM_ASSIGN_OR_RETURN(proj,
                              allocate(backend, scratch, DType::kF32, Dims({n, mixer.down.rows})));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, proj, flat, mixer.down, xn_q8));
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
    COOKILLM_ASSIGN_OR_RETURN(gate, allocate(backend, scratch, DType::kF32, streams.shape()));
    TensorView gate_flat;
    COOKILLM_ASSIGN_OR_RETURN(
        gate_flat,
        TensorView::contiguous(gate.data(), DType::kF32, Dims({n, width}), backend.device()));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, gate_flat, lo, mixer.up, lo_q8));
    return hc_mix(backend, mixed, xn, gate, mixed_q8);
  }();
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

} // namespace cookillm::qwen4
