#include "model/qwen4/moe.hpp"

#include "kernels/f32_activation.hpp"
#include "kernels/ggml_matvec.hpp"
#include "kernels/moe_routing.hpp"

#include <string>

namespace cookillm::qwen4 {

Result<Moe> load_moe(Backend& backend, DeviceArena& arena, const GgufCheckpoint& checkpoint,
                     int layer, const Config& config) {
  const std::string p = "blk." + std::to_string(layer) + ".";
  Moe m;
  COOKILLM_ASSIGN_OR_RETURN(m.router,
                            load_matrix(backend, arena, checkpoint, p + "ffn_gate_inp.weight",
                                        config.experts, config.hidden));
  COOKILLM_ASSIGN_OR_RETURN(m.gate,
                            load_experts(backend, arena, checkpoint, p + "ffn_gate_exps.weight",
                                         config.experts, config.expert_ffn, config.hidden));
  COOKILLM_ASSIGN_OR_RETURN(m.up, load_experts(backend, arena, checkpoint, p + "ffn_up_exps.weight",
                                               config.experts, config.expert_ffn, config.hidden));
  COOKILLM_ASSIGN_OR_RETURN(m.down,
                            load_experts(backend, arena, checkpoint, p + "ffn_down_exps.weight",
                                         config.experts, config.hidden, config.expert_ffn));
  COOKILLM_ASSIGN_OR_RETURN(
      m.shared_router,
      load_matrix(backend, arena, checkpoint, p + "ffn_gate_inp_shexp.weight", 1, config.hidden));
  COOKILLM_ASSIGN_OR_RETURN(m.shared_gate,
                            load_matrix(backend, arena, checkpoint, p + "ffn_gate_shexp.weight",
                                        config.shared_ffn, config.hidden));
  COOKILLM_ASSIGN_OR_RETURN(m.shared_up,
                            load_matrix(backend, arena, checkpoint, p + "ffn_up_shexp.weight",
                                        config.shared_ffn, config.hidden));
  COOKILLM_ASSIGN_OR_RETURN(m.shared_down,
                            load_matrix(backend, arena, checkpoint, p + "ffn_down_shexp.weight",
                                        config.hidden, config.shared_ffn));
  return m;
}

Status moe_decode(Backend& backend, DeviceArena& scratch, const TensorView& out,
                  const TensorView& x, const TensorView& q8, const Moe& layer, const Step& step,
                  const Config& config) {
  const std::int64_t n = step.n;
  const std::int64_t k = config.experts_used;
  const std::int64_t ffn = config.expert_ffn;
  const Device device = backend.device();
  const DeviceArena::Mark before = scratch.mark();
  const Status status = [&]() -> Status {
    TensorView logits;
    COOKILLM_ASSIGN_OR_RETURN(logits,
                              allocate(backend, scratch, DType::kF32, Dims({n, config.experts})));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, logits, x, layer.router));
    TensorView ids;
    COOKILLM_ASSIGN_OR_RETURN(ids, allocate(backend, scratch, DType::kI32, Dims({n, k})));
    TensorView weights;
    COOKILLM_ASSIGN_OR_RETURN(weights, allocate(backend, scratch, DType::kF32, Dims({n, k})));
    COOKILLM_RETURN_IF_ERROR(moe_route(backend, ids, weights, logits));

    // Every chosen expert of a token reads the same activations.
    TensorView x_q8;
    COOKILLM_ASSIGN_OR_RETURN(
        x_q8, TensorView::contiguous(q8.data(), DType::kU8, Dims({n, 1, q8.shape()[1]}), device));
    const Dims hidden_shape({n, k, ffn});
    TensorView gate;
    COOKILLM_ASSIGN_OR_RETURN(gate, allocate(backend, scratch, DType::kF32, hidden_shape));
    TensorView up;
    COOKILLM_ASSIGN_OR_RETURN(up, allocate(backend, scratch, DType::kF32, hidden_shape));
    COOKILLM_RETURN_IF_ERROR(expert_linear(backend, gate, x_q8, ids, layer.gate));
    COOKILLM_RETURN_IF_ERROR(expert_linear(backend, up, x_q8, ids, layer.up));
    COOKILLM_RETURN_IF_ERROR(swiglu_f32(backend, gate, gate, up));
    TensorView act_rows;
    COOKILLM_ASSIGN_OR_RETURN(
        act_rows, TensorView::contiguous(gate.data(), DType::kF32, Dims({n * k, ffn}), device));
    TensorView act_q8;
    COOKILLM_ASSIGN_OR_RETURN(act_q8, quantize(backend, scratch, act_rows));
    TensorView act_q8_slots;
    COOKILLM_ASSIGN_OR_RETURN(
        act_q8_slots,
        TensorView::contiguous(act_q8.data(), DType::kU8, Dims({n, k, act_q8.shape()[1]}), device));
    TensorView routed;
    COOKILLM_ASSIGN_OR_RETURN(routed,
                              allocate(backend, scratch, DType::kF32, Dims({n, k, config.hidden})));
    COOKILLM_RETURN_IF_ERROR(expert_linear(backend, routed, act_q8_slots, ids, layer.down));

    const Dims shared_shape({n, config.shared_ffn});
    TensorView shared_gate;
    COOKILLM_ASSIGN_OR_RETURN(shared_gate, allocate(backend, scratch, DType::kF32, shared_shape));
    TensorView shared_up;
    COOKILLM_ASSIGN_OR_RETURN(shared_up, allocate(backend, scratch, DType::kF32, shared_shape));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, shared_gate, x, layer.shared_gate, q8));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, shared_up, x, layer.shared_up, q8));
    COOKILLM_RETURN_IF_ERROR(swiglu_f32(backend, shared_gate, shared_gate, shared_up));
    TensorView shared;
    COOKILLM_ASSIGN_OR_RETURN(shared,
                              allocate(backend, scratch, DType::kF32, Dims({n, config.hidden})));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, shared, shared_gate, layer.shared_down));
    TensorView shared_logit;
    COOKILLM_ASSIGN_OR_RETURN(shared_logit, allocate(backend, scratch, DType::kF32, Dims({n, 1})));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, shared_logit, x, layer.shared_router));
    return moe_combine(backend, out, routed, weights, shared, shared_logit);
  }();
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

} // namespace cookillm::qwen4
