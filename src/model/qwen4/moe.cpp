#include "model/qwen4/moe.hpp"

#include "kernels/ggml_matvec.hpp"
#include "kernels/moe_routing.hpp"
#include "model/qwen4/state.hpp"

#include <algorithm>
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

std::size_t moe_scratch_bytes(const Backend& backend, const Moe& layer, std::int64_t n,
                              const Config& config) {
  const std::int64_t k = config.experts_used;
  // Innermost first, as moe_decode allocates them: each tensor is held while what follows runs.
  // The router, the shared products and the experts' down product quantize their own input;
  // gate and up, and the shared gate and up, read x's q8_1 form.
  const std::size_t shared_router = aligned_f32_bytes(Dims({n, 1})) +
                                    linear_scratch_bytes(backend, layer.shared_router, n, false);
  const std::size_t shared =
      aligned_f32_bytes(Dims({n, config.hidden})) +
      std::max(linear_scratch_bytes(backend, layer.shared_down, n, false), shared_router);
  const std::size_t shared_gate =
      aligned_f32_bytes(Dims({n, config.shared_ffn})) +
      std::max(swiglu_linear_scratch_bytes(backend, layer.shared_gate, layer.shared_up, n, true),
               shared);
  const std::size_t routed =
      aligned_f32_bytes(Dims({n, k, config.hidden})) +
      std::max(expert_linear_scratch_bytes(backend, layer.down, n, k, k, false), shared_gate);
  const std::size_t experts =
      aligned_bytes(DType::kI32, Dims({n, k})) + aligned_f32_bytes(Dims({n, k})) +
      aligned_f32_bytes(Dims({n, k, config.expert_ffn})) +
      std::max(expert_swiglu_linear_scratch_bytes(backend, layer.gate, layer.up, n, k, 1, true),
               routed);
  return aligned_f32_bytes(Dims({n, config.experts})) +
         std::max(linear_scratch_bytes(backend, layer.router, n, false), experts);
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
    TensorView x_experts;
    COOKILLM_ASSIGN_OR_RETURN(
        x_experts,
        TensorView::contiguous(x.data(), DType::kF32, Dims({n, 1, config.hidden}), device));
    TensorView x_q8;
    COOKILLM_ASSIGN_OR_RETURN(
        x_q8, TensorView::contiguous(q8.data(), DType::kU8, Dims({n, 1, q8.shape()[1]}), device));
    TensorView gate;
    COOKILLM_ASSIGN_OR_RETURN(gate, allocate(backend, scratch, DType::kF32, Dims({n, k, ffn})));
    COOKILLM_RETURN_IF_ERROR(
        expert_swiglu_linear(backend, scratch, gate, x_experts, ids, layer.gate, layer.up, x_q8));
    TensorView routed;
    COOKILLM_ASSIGN_OR_RETURN(routed,
                              allocate(backend, scratch, DType::kF32, Dims({n, k, config.hidden})));
    COOKILLM_RETURN_IF_ERROR(expert_linear(backend, scratch, routed, gate, ids, layer.down));

    TensorView shared_gate;
    COOKILLM_ASSIGN_OR_RETURN(
        shared_gate, allocate(backend, scratch, DType::kF32, Dims({n, config.shared_ffn})));
    COOKILLM_RETURN_IF_ERROR(
        swiglu_linear(backend, scratch, shared_gate, x, layer.shared_gate, layer.shared_up, q8));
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
