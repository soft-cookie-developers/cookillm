#include "model/qwen4/deltanet.hpp"

#include "core/allocator.hpp"
#include "kernels/f32_norm.hpp"
#include "kernels/gated_delta_f32.hpp"
#include "model/qwen4/state.hpp"

#include <string>

namespace cookillm::qwen4 {

Result<DeltaNet> load_deltanet(Backend& backend, DeviceArena& arena,
                               const GgufCheckpoint& checkpoint, int layer, const Config& config) {
  const std::string p = "blk." + std::to_string(layer) + ".";
  DeltaNet d;
  COOKILLM_ASSIGN_OR_RETURN(
      d.qkvz, load_matrix(backend, arena, checkpoint, p + "attn_qkv_gate.weight",
                          config.conv_channels() + config.value_width(), config.hidden));
  COOKILLM_ASSIGN_OR_RETURN(d.beta_alpha,
                            load_matrix(backend, arena, checkpoint, p + "ssm_beta_alpha.weight",
                                        2 * config.value_heads, config.hidden));
  COOKILLM_ASSIGN_OR_RETURN(d.conv, load_f32(backend, arena, checkpoint, p + "ssm_conv1d.weight",
                                             Dims({config.conv_channels(), config.conv_kernel})));
  COOKILLM_ASSIGN_OR_RETURN(d.dt_bias, load_f32(backend, arena, checkpoint, p + "ssm_dt.bias",
                                                Dims({config.value_heads})));
  COOKILLM_ASSIGN_OR_RETURN(
      d.a, load_f32(backend, arena, checkpoint, p + "ssm_a", Dims({config.value_heads})));
  COOKILLM_ASSIGN_OR_RETURN(d.norm, load_f32(backend, arena, checkpoint, p + "ssm_norm.weight",
                                             Dims({config.delta_head_dim})));
  COOKILLM_ASSIGN_OR_RETURN(d.out, load_matrix(backend, arena, checkpoint, p + "ssm_out.weight",
                                               config.hidden, config.value_width()));
  return d;
}

namespace {

Dims conv_state_shape(const Config& config, std::int64_t slots) {
  return Dims({slots, config.conv_channels(), config.conv_kernel - 1});
}

Dims recurrent_state_shape(const Config& config, std::int64_t slots) {
  return Dims({slots, config.value_heads, config.delta_head_dim, config.delta_head_dim});
}

} // namespace

Result<DeltaNetState> create_deltanet_state(Backend& backend, DeviceArena& arena,
                                            const Config& config, std::int64_t slots) {
  DeltaNetState s;
  COOKILLM_ASSIGN_OR_RETURN(s.conv, zeroed_f32(backend, arena, conv_state_shape(config, slots)));
  COOKILLM_ASSIGN_OR_RETURN(s.recurrent,
                            zeroed_f32(backend, arena, recurrent_state_shape(config, slots)));
  return s;
}

std::size_t deltanet_state_bytes(const Config& config, std::int64_t slots) {
  return aligned_f32_bytes(conv_state_shape(config, slots)) +
         aligned_f32_bytes(recurrent_state_shape(config, slots));
}

Status deltanet_decode(Backend& backend, DeviceArena& scratch, const TensorView& out,
                       const TensorView& x, const TensorView& q8, const DeltaNet& layer,
                       const DeltaNetState& state, const Step& step, const Config& config) {
  const std::int64_t n = step.n;
  const std::int64_t channels = config.conv_channels();
  const std::int64_t width = channels + config.value_width();
  const Device device = backend.device();
  const DeviceArena::Mark before = scratch.mark();
  const Status status = [&]() -> Status {
    TensorView qkvz;
    COOKILLM_ASSIGN_OR_RETURN(qkvz, allocate(backend, scratch, DType::kF32, Dims({n, width})));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, qkvz, x, layer.qkvz, q8));
    TensorView beta_alpha;
    COOKILLM_ASSIGN_OR_RETURN(
        beta_alpha, allocate(backend, scratch, DType::kF32, Dims({n, 2 * config.value_heads})));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, beta_alpha, x, layer.beta_alpha, q8));

    TensorView qkv;
    COOKILLM_ASSIGN_OR_RETURN(qkv, qkvz.narrow(1, 0, channels));
    TensorView conv;
    COOKILLM_ASSIGN_OR_RETURN(conv, allocate(backend, scratch, DType::kF32, Dims({n, channels})));
    COOKILLM_RETURN_IF_ERROR(
        conv1d_silu_f32(backend, conv, qkv, state.conv, layer.conv, step.slots));

    const Dims heads({n, config.value_heads, config.delta_head_dim});
    TensorView core;
    COOKILLM_ASSIGN_OR_RETURN(core, allocate(backend, scratch, DType::kF32, heads));
    COOKILLM_RETURN_IF_ERROR(gated_delta_step_f32(backend, core, conv, beta_alpha, layer.dt_bias,
                                                  layer.a, state.recurrent, step.slots,
                                                  config.key_heads, config.rms_eps));

    // z: the value-width rows after the qkv rows, viewed per value head.
    TensorView z;
    COOKILLM_ASSIGN_OR_RETURN(
        z, TensorView::strided(static_cast<float*>(qkvz.data()) + channels, DType::kF32, heads,
                               Dims({width, config.delta_head_dim, 1}), device));
    COOKILLM_RETURN_IF_ERROR(
        rms_norm_sigmoid_gated_f32(backend, core, core, z, layer.norm, config.rms_eps));
    TensorView flat;
    COOKILLM_ASSIGN_OR_RETURN(
        flat,
        TensorView::contiguous(core.data(), DType::kF32, Dims({n, config.value_width()}), device));
    return linear(backend, scratch, out, flat, layer.out);
  }();
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

} // namespace cookillm::qwen4
