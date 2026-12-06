#include "model/decoder_layer.hpp"

#include "kernels/norm.hpp"
#include "model/weights.hpp"

#include <type_traits>

namespace cookillm {
namespace {

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "decoder_layer: " + what);
}

Result<TensorView> load_norm(Backend& backend, DeviceArena& weights,
                             const ShardedCheckpoint& checkpoint, const std::string& name,
                             std::int64_t hidden) {
  TensorView norm;
  COOKILLM_ASSIGN_OR_RETURN(norm, upload_tensor(backend, weights, checkpoint, name));
  if (norm.dtype() != DType::kBF16 || norm.shape() != Dims({hidden})) {
    return invalid(name + " is " + std::string(dtype_name(norm.dtype())) + " " +
                   norm.shape().to_string() + ", expected BF16 [" + std::to_string(hidden) + "]");
  }
  return norm;
}

// Memory from `scratch` viewed as BF16 of `shape`.
Result<TensorView> scratch_bf16(Backend& backend, DeviceArena& scratch, Dims shape) {
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(data, scratch.allocate(static_cast<std::size_t>(shape.product()) * 2));
  return TensorView::contiguous(data, DType::kBF16, shape, backend.device());
}

} // namespace

std::string decoder_layer_prefix(int index) {
  return "model.language_model.layers." + std::to_string(index);
}

Result<DecoderLayer> load_decoder_layer(Backend& backend, DeviceArena& weights,
                                        DeviceArena& staging, const ShardedCheckpoint& checkpoint,
                                        int index, const TextConfig& config) {
  if (index < 0 || index >= static_cast<int>(config.layer_types.size())) {
    return invalid("layer " + std::to_string(index) + " is outside the config's " +
                   std::to_string(config.layer_types.size()));
  }
  const std::string prefix = decoder_layer_prefix(index);
  DecoderLayer layer;
  layer.eps = static_cast<float>(config.rms_norm_eps);
  COOKILLM_ASSIGN_OR_RETURN(layer.input_norm,
                            load_norm(backend, weights, checkpoint,
                                      prefix + ".input_layernorm.weight", config.hidden_size));
  COOKILLM_ASSIGN_OR_RETURN(layer.post_norm, load_norm(backend, weights, checkpoint,
                                                       prefix + ".post_attention_layernorm.weight",
                                                       config.hidden_size));
  switch (config.layer_types[static_cast<std::size_t>(index)]) {
  case LayerType::kLinearAttention: {
    GatedDeltaNet net;
    COOKILLM_ASSIGN_OR_RETURN(net, load_gated_deltanet(backend, weights, staging, checkpoint,
                                                       prefix + ".linear_attn", config));
    layer.mixer = std::move(net);
    break;
  }
  case LayerType::kFullAttention: {
    FullAttention attention;
    COOKILLM_ASSIGN_OR_RETURN(attention, load_full_attention(backend, weights, staging, checkpoint,
                                                             prefix + ".self_attn", config));
    layer.mixer = std::move(attention);
    break;
  }
  }
  COOKILLM_ASSIGN_OR_RETURN(layer.mlp,
                            load_mlp(backend, weights, staging, checkpoint, prefix + ".mlp"));
  if (layer.mlp.gate.in_features != config.hidden_size) {
    return invalid("the MLP under " + prefix + " does not take the hidden size");
  }
  // The norms' copies must land before the checkpoint may be unmapped.
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());
  return layer;
}

Result<LayerCache> create_layer_cache(Backend& backend, DeviceArena& arena,
                                      const DecoderLayer& layer, std::int64_t slots,
                                      std::int64_t blocks, std::int64_t block_size) {
  if (const auto* net = std::get_if<GatedDeltaNet>(&layer.mixer)) {
    DeltaNetState state;
    COOKILLM_ASSIGN_OR_RETURN(state, create_deltanet_state(backend, arena, *net, slots));
    return LayerCache(state);
  }
  KvCacheLayer cache;
  COOKILLM_ASSIGN_OR_RETURN(cache, create_kv_cache_layer(backend, arena,
                                                         std::get<FullAttention>(layer.mixer),
                                                         blocks, block_size));
  return LayerCache(cache);
}

Status decoder_layer_decode(Backend& backend, const TensorView& out, const TensorView& residual,
                            const TensorView& in, const DecoderLayer& layer,
                            const LayerCache& cache, const StepBatch& batch, DeviceArena& scratch) {
  if (in.rank() != 2) {
    return invalid("in has shape " + in.shape().to_string() + ", expected rank 2");
  }
  const DeviceArena::Mark before = scratch.mark();
  const Status status = [&]() -> Status {
    COOKILLM_RETURN_IF_ERROR(add_rms_norm(backend, in, residual, in, layer.input_norm, layer.eps));
    TensorView mixed;
    COOKILLM_ASSIGN_OR_RETURN(mixed, scratch_bf16(backend, scratch, in.shape()));
    const Status mixer = std::visit(
        [&](const auto& m) -> Status {
          using Mixer = std::decay_t<decltype(m)>;
          if constexpr (std::is_same_v<Mixer, GatedDeltaNet>) {
            const auto* state = std::get_if<DeltaNetState>(&cache);
            if (state == nullptr) {
              return invalid("a Gated DeltaNet layer was given an attention cache");
            }
            return gated_deltanet_decode(backend, mixed, in, m, *state, batch.state_slots, scratch);
          } else {
            const auto* kv = std::get_if<KvCacheLayer>(&cache);
            if (kv == nullptr) {
              return invalid("a full attention layer was given a DeltaNet state");
            }
            return full_attention_decode(backend, mixed, in, m, *kv, batch.attention, scratch);
          }
        },
        layer.mixer);
    COOKILLM_RETURN_IF_ERROR(mixer);
    COOKILLM_RETURN_IF_ERROR(
        add_rms_norm(backend, in, residual, mixed, layer.post_norm, layer.eps));
    return mlp_forward(backend, out, in, layer.mlp, scratch);
  }();
  // Work on the backend runs in order, so the intermediates are not reused before it is done.
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

} // namespace cookillm
