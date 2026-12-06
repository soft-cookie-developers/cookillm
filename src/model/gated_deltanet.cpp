#include "model/gated_deltanet.hpp"

#include "kernels/dense_linear.hpp"
#include "kernels/gated_delta.hpp"
#include "kernels/norm.hpp"
#include "model/mlp.hpp"
#include "model/weights.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

namespace cookillm {
namespace {

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "gated_deltanet: " + what);
}

Result<TensorView> scratch_tensor(Backend& backend, DeviceArena& scratch, DType dtype, Dims shape) {
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(
      data, scratch.allocate(static_cast<std::size_t>(shape.product()) * dtype_size(dtype)));
  return TensorView::contiguous(data, dtype, shape, backend.device());
}

// A zeroed tensor of `shape` from `arena`.
Result<TensorView> zeroed(Backend& backend, DeviceArena& arena, DType dtype, Dims shape) {
  const auto bytes = static_cast<std::size_t>(shape.product()) * dtype_size(dtype);
  const std::vector<std::uint8_t> zeros(bytes, 0);
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(data, arena.allocate(bytes));
  COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(data, zeros.data(), bytes));
  return TensorView::contiguous(data, dtype, shape, backend.device());
}

// The [rows, dim] view of a contiguous tensor's memory.
Result<TensorView> as_rows(const Backend& backend, const TensorView& view, std::int64_t dim) {
  return TensorView::contiguous(view.data(), view.dtype(), Dims({view.numel() / dim, dim}),
                                backend.device());
}

} // namespace

Result<GatedDeltaNet> load_gated_deltanet(Backend& backend, DeviceArena& weights,
                                          DeviceArena& staging, const ShardedCheckpoint& checkpoint,
                                          const std::string& prefix, const TextConfig& config) {
  GatedDeltaNet layer;
  layer.key_heads = config.linear_num_key_heads;
  layer.value_heads = config.linear_num_value_heads;
  layer.key_dim = config.linear_key_head_dim;
  layer.value_dim = config.linear_value_head_dim;
  layer.eps = static_cast<float>(config.rms_norm_eps);
  const std::int64_t width = config.linear_conv_kernel_dim;
  for (const auto& [linear, name] :
       {std::pair{&layer.in_proj_qkv, ".in_proj_qkv"}, std::pair{&layer.in_proj_z, ".in_proj_z"},
        std::pair{&layer.out_proj, ".out_proj"}}) {
    COOKILLM_ASSIGN_OR_RETURN(
        *linear, load_int4_linear(backend, weights, staging, checkpoint, prefix + name));
  }
  for (const auto& [view, name] :
       {std::pair{&layer.in_proj_a, ".in_proj_a.weight"},
        std::pair{&layer.in_proj_b, ".in_proj_b.weight"},
        std::pair{&layer.conv_weight, ".conv1d.weight"}, std::pair{&layer.a_log, ".A_log"},
        std::pair{&layer.dt_bias, ".dt_bias"}, std::pair{&layer.norm, ".norm.weight"}}) {
    COOKILLM_ASSIGN_OR_RETURN(*view, upload_tensor(backend, weights, checkpoint, prefix + name));
  }
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());

  const std::int64_t hidden = config.hidden_size;
  const std::int64_t channels = layer.conv_channels();
  const Dims heads({layer.value_heads});
  // The checkpoint keeps the depthwise conv weight as [channels, 1, width].
  if (layer.conv_weight.shape() != Dims({channels, 1, width})) {
    return invalid("conv1d.weight under " + prefix + " has shape " +
                   layer.conv_weight.shape().to_string());
  }
  COOKILLM_ASSIGN_OR_RETURN(layer.conv_weight,
                            TensorView::contiguous(layer.conv_weight.data(), DType::kBF16,
                                                   Dims({channels, width}), backend.device()));
  if (layer.in_proj_qkv.in_features != hidden || layer.in_proj_qkv.out_features != channels ||
      layer.in_proj_z.in_features != hidden ||
      layer.in_proj_z.out_features != layer.value_width() ||
      layer.out_proj.in_features != layer.value_width() || layer.out_proj.out_features != hidden ||
      layer.in_proj_a.shape() != Dims({layer.value_heads, hidden}) ||
      layer.in_proj_b.shape() != Dims({layer.value_heads, hidden}) ||
      layer.a_log.shape() != heads || layer.dt_bias.shape() != heads ||
      layer.norm.shape() != Dims({layer.value_dim}) || layer.value_heads % layer.key_heads != 0) {
    return invalid("tensors under " + prefix + " do not match the config's shapes");
  }
  for (const TensorView* view : {&layer.in_proj_a, &layer.in_proj_b, &layer.conv_weight,
                                 &layer.a_log, &layer.dt_bias, &layer.norm}) {
    if (view->dtype() != DType::kBF16) {
      return invalid("tensors under " + prefix + " are expected in BF16");
    }
  }
  return layer;
}

Result<DeltaNetState> create_deltanet_state(Backend& backend, DeviceArena& arena,
                                            const GatedDeltaNet& layer, std::int64_t slots) {
  if (slots <= 0) {
    return invalid("a state needs at least one slot");
  }
  DeltaNetState state;
  COOKILLM_ASSIGN_OR_RETURN(
      state.conv, zeroed(backend, arena, DType::kBF16,
                         Dims({slots, layer.conv_channels(), layer.conv_weight.shape()[1] - 1})));
  COOKILLM_ASSIGN_OR_RETURN(
      state.recurrent, zeroed(backend, arena, DType::kF32,
                              Dims({slots, layer.value_heads, layer.value_dim, layer.key_dim})));
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());
  return state;
}

Result<DeltaNetProjections> deltanet_project(Backend& backend, const TensorView& in,
                                             const GatedDeltaNet& layer, DeviceArena& scratch) {
  if (in.rank() != 2) {
    return invalid("in has shape " + in.shape().to_string() + ", expected rank 2");
  }
  const std::int64_t tokens = in.shape()[0];
  DeltaNetProjections p;
  COOKILLM_ASSIGN_OR_RETURN(
      p.qkv, scratch_tensor(backend, scratch, DType::kBF16, Dims({tokens, layer.conv_channels()})));
  COOKILLM_ASSIGN_OR_RETURN(
      p.z, scratch_tensor(backend, scratch, DType::kBF16, Dims({tokens, layer.value_width()})));
  COOKILLM_ASSIGN_OR_RETURN(
      p.a, scratch_tensor(backend, scratch, DType::kBF16, Dims({tokens, layer.value_heads})));
  COOKILLM_ASSIGN_OR_RETURN(
      p.b, scratch_tensor(backend, scratch, DType::kBF16, Dims({tokens, layer.value_heads})));
  COOKILLM_RETURN_IF_ERROR(int4_linear(backend, p.qkv, in, layer.in_proj_qkv, scratch));
  COOKILLM_RETURN_IF_ERROR(int4_linear(backend, p.z, in, layer.in_proj_z, scratch));
  COOKILLM_RETURN_IF_ERROR(bf16_linear(backend, p.a, in, layer.in_proj_a));
  COOKILLM_RETURN_IF_ERROR(bf16_linear(backend, p.b, in, layer.in_proj_b));
  return p;
}

Status deltanet_convolve(Backend& backend, const TensorView& conv, const TensorView& qkv,
                         const GatedDeltaNet& layer, const DeltaNetState& state,
                         const TensorView& slots) {
  return causal_conv1d_update(backend, conv, qkv, state.conv, layer.conv_weight, slots);
}

Status deltanet_recur(Backend& backend, const TensorView& core, const TensorView& conv,
                      const TensorView& a, const TensorView& b, const GatedDeltaNet& layer,
                      const DeltaNetState& state, const TensorView& slots) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(layer.key_dim));
  return gated_delta_rule_decode(backend, core, conv, a, b, layer.a_log, layer.dt_bias,
                                 state.recurrent, slots, scale);
}

Status deltanet_norm(Backend& backend, const TensorView& normed, const TensorView& core,
                     const TensorView& z, const GatedDeltaNet& layer) {
  if (core.rank() != 3 || normed.rank() != 3 || !core.is_contiguous() || !normed.is_contiguous()) {
    return invalid("core and normed must be contiguous [tokens, value_heads, value_dim]");
  }
  TensorView normed_rows;
  COOKILLM_ASSIGN_OR_RETURN(normed_rows, as_rows(backend, normed, layer.value_dim));
  TensorView core_rows;
  COOKILLM_ASSIGN_OR_RETURN(core_rows, as_rows(backend, core, layer.value_dim));
  TensorView z_rows;
  COOKILLM_ASSIGN_OR_RETURN(z_rows, as_rows(backend, z, layer.value_dim));
  return rms_norm_gated(backend, normed_rows, core_rows, z_rows, layer.norm, layer.eps);
}

Status deltanet_output(Backend& backend, const TensorView& out, const TensorView& normed,
                       const GatedDeltaNet& layer, DeviceArena& scratch) {
  if (normed.rank() != 3 || !normed.is_contiguous()) {
    return invalid("normed must be contiguous [tokens, value_heads, value_dim]");
  }
  TensorView rows;
  COOKILLM_ASSIGN_OR_RETURN(rows, as_rows(backend, normed, layer.value_width()));
  return int4_linear(backend, out, rows, layer.out_proj, scratch);
}

Status gated_deltanet_decode(Backend& backend, const TensorView& out, const TensorView& in,
                             const GatedDeltaNet& layer, const DeltaNetState& state,
                             const TensorView& slots, DeviceArena& scratch) {
  const DeviceArena::Mark before = scratch.mark();
  const Status status = [&]() -> Status {
    DeltaNetProjections p;
    COOKILLM_ASSIGN_OR_RETURN(p, deltanet_project(backend, in, layer, scratch));
    const std::int64_t tokens = in.shape()[0];
    const Dims heads({tokens, layer.value_heads, layer.value_dim});
    TensorView conv;
    COOKILLM_ASSIGN_OR_RETURN(conv, scratch_tensor(backend, scratch, DType::kBF16,
                                                   Dims({tokens, layer.conv_channels()})));
    TensorView core;
    COOKILLM_ASSIGN_OR_RETURN(core, scratch_tensor(backend, scratch, DType::kBF16, heads));
    TensorView normed;
    COOKILLM_ASSIGN_OR_RETURN(normed, scratch_tensor(backend, scratch, DType::kBF16, heads));
    COOKILLM_RETURN_IF_ERROR(deltanet_convolve(backend, conv, p.qkv, layer, state, slots));
    COOKILLM_RETURN_IF_ERROR(deltanet_recur(backend, core, conv, p.a, p.b, layer, state, slots));
    COOKILLM_RETURN_IF_ERROR(deltanet_norm(backend, normed, core, p.z, layer));
    return deltanet_output(backend, out, normed, layer, scratch);
  }();
  // Work on the backend runs in order, so the intermediates are not reused before it is done.
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

} // namespace cookillm
