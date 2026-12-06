#include "model/model.hpp"

#include "core/allocator.hpp"
#include "kernels/embedding.hpp"
#include "kernels/linear.hpp"
#include "kernels/norm.hpp"
#include "model/weights.hpp"

#include <algorithm>
#include <string>
#include <variant>

namespace cookillm {
namespace {

constexpr const char* kEmbed = "model.language_model.embed_tokens";
constexpr const char* kNorm = "model.language_model.norm.weight";
constexpr const char* kLmHead = "lm_head";

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "model: " + what);
}

std::size_t aligned(std::size_t bytes) {
  return (bytes + kAllocationAlignment - 1) / kAllocationAlignment * kAllocationAlignment;
}

Result<int> layer_count(const TextConfig& config, const ModelLoadOptions& options) {
  const int all = config.num_hidden_layers;
  if (options.layers > all) {
    return invalid("asked for " + std::to_string(options.layers) + " layers of " +
                   std::to_string(all));
  }
  return options.layers < 0 ? all : options.layers;
}

bool starts_with(const std::string& name, const std::string& prefix) {
  return name.compare(0, prefix.size(), prefix) == 0;
}

// Memory from `scratch` viewed as BF16 of `shape`.
Result<TensorView> scratch_bf16(Backend& backend, DeviceArena& scratch, Dims shape) {
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(data, scratch.allocate(static_cast<std::size_t>(shape.product()) * 2));
  return TensorView::contiguous(data, DType::kBF16, shape, backend.device());
}

} // namespace

Result<ModelMemory> model_memory(const Backend& backend, const ShardedCheckpoint& checkpoint,
                                 const TextConfig& config, const ModelLoadOptions& options) {
  int layers = 0;
  COOKILLM_ASSIGN_OR_RETURN(layers, layer_count(config, options));
  std::vector<std::string> prefixes = {kEmbed, kNorm, std::string(kLmHead) + "."};
  for (int i = 0; i < layers; ++i) {
    prefixes.push_back(decoder_layer_prefix(i) + ".");
  }
  // Every tensor the model keeps takes its own bytes, except that an int4 linear's packed weights
  // and scales take what the backend's prepared layout needs. The staging arena holds one int4
  // linear's packed weights and scales at a time, and while one is prepared on the GPU the weights
  // arena briefly holds a second copy of its packed weights.
  ModelMemory memory;
  std::size_t largest_packed = 0;
  for (const CheckpointTensor& tensor : checkpoint.tensors()) {
    const std::string& name = tensor.info->name;
    if (name.size() >= 13 && name.compare(name.size() - 13, 13, ".weight_shape") == 0) {
      continue;
    }
    if (std::none_of(prefixes.begin(), prefixes.end(),
                     [&](const std::string& p) { return starts_with(name, p); })) {
      continue;
    }
    const bool int8_part = starts_with(name, kEmbed) || starts_with(name, kLmHead);
    const bool packed = name.find(".weight_packed") != std::string::npos;
    if (!int8_part && name.find(".weight_scale") != std::string::npos) {
      continue; // counted with its packed weights
    }
    const std::size_t bytes = aligned(tensor.info->nbytes());
    if (int8_part || !packed) {
      memory.weights += bytes;
      continue;
    }
    const std::string scale_name = name.substr(0, name.size() - 7) + "_scale";
    const CheckpointTensor scales = checkpoint.find(scale_name);
    if (scales.info == nullptr || tensor.info->shape.rank() != 2 ||
        scales.info->shape.rank() != 2 || scales.info->shape[1] == 0) {
      return invalid(name + " has no matching " + scale_name);
    }
    const std::int64_t out_features = tensor.info->shape[0];
    const std::int64_t in_features = tensor.info->shape[1] * 8;
    const auto group_size = static_cast<int>(in_features / scales.info->shape[1]);
    memory.weights += int4_linear_weight_bytes(backend, out_features, in_features, group_size);
    largest_packed = std::max(largest_packed, bytes);
    memory.staging = std::max(memory.staging, bytes + aligned(scales.info->nbytes()));
  }
  memory.weights += largest_packed;
  return memory;
}

Result<Model> load_model(Backend& backend, DeviceArena& weights, DeviceArena& staging,
                         const ShardedCheckpoint& checkpoint, const TextConfig& config,
                         const ModelLoadOptions& options) {
  int layers = 0;
  COOKILLM_ASSIGN_OR_RETURN(layers, layer_count(config, options));
  Model model;
  model.config = config;

  COOKILLM_ASSIGN_OR_RETURN(
      model.embed_table,
      upload_tensor(backend, weights, checkpoint, std::string(kEmbed) + ".weight_packed"));
  COOKILLM_ASSIGN_OR_RETURN(
      model.embed_scales,
      upload_tensor(backend, weights, checkpoint, std::string(kEmbed) + ".weight_scale"));
  if (model.embed_table.dtype() != DType::kI32 || model.embed_table.rank() != 2 ||
      model.embed_table.shape()[1] * 4 != config.hidden_size ||
      model.embed_scales.dtype() != DType::kBF16 || model.embed_scales.rank() != 2 ||
      model.embed_scales.shape()[0] != model.embed_table.shape()[0] ||
      model.embed_scales.shape()[1] == 0 ||
      config.hidden_size % model.embed_scales.shape()[1] != 0) {
    return invalid("embed_tokens is not int8 packed rows of the hidden size with BF16 scales");
  }
  model.embed_group_size = static_cast<int>(config.hidden_size / model.embed_scales.shape()[1]);

  for (int i = 0; i < layers; ++i) {
    DecoderLayer layer;
    COOKILLM_ASSIGN_OR_RETURN(layer,
                              load_decoder_layer(backend, weights, staging, checkpoint, i, config));
    model.layers.push_back(std::move(layer));
    if (options.on_layer) {
      options.on_layer(i + 1, layers);
    }
  }

  COOKILLM_ASSIGN_OR_RETURN(model.norm, upload_tensor(backend, weights, checkpoint, kNorm));
  if (model.norm.dtype() != DType::kBF16 || model.norm.shape() != Dims({config.hidden_size})) {
    return invalid("the final norm is not BF16 of the hidden size");
  }
  TensorView head_weight;
  COOKILLM_ASSIGN_OR_RETURN(head_weight, upload_tensor(backend, weights, checkpoint,
                                                       std::string(kLmHead) + ".weight_packed"));
  TensorView head_scales;
  COOKILLM_ASSIGN_OR_RETURN(head_scales, upload_tensor(backend, weights, checkpoint,
                                                       std::string(kLmHead) + ".weight_scale"));
  if (head_scales.rank() != 2 || head_scales.shape()[1] == 0 ||
      config.hidden_size % head_scales.shape()[1] != 0) {
    return invalid("lm_head scales do not divide the hidden size into groups");
  }
  COOKILLM_ASSIGN_OR_RETURN(
      model.lm_head,
      make_int8_linear(backend, head_weight, head_scales,
                       static_cast<int>(config.hidden_size / head_scales.shape()[1])));
  if (model.lm_head.in_features != config.hidden_size ||
      model.lm_head.out_features != config.vocab_size) {
    return invalid("lm_head is " + head_weight.shape().to_string() + " packed, not the hidden " +
                   "size to the vocabulary");
  }
  // The copies must land before the checkpoint may be unmapped.
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());
  return model;
}

std::size_t model_cache_bytes(const Model& model, std::int64_t slots, std::int64_t blocks,
                              std::int64_t block_size) {
  std::size_t bytes = 0;
  for (const DecoderLayer& layer : model.layers) {
    if (const auto* net = std::get_if<GatedDeltaNet>(&layer.mixer)) {
      const auto width = static_cast<std::size_t>(model.config.linear_conv_kernel_dim);
      bytes += aligned(static_cast<std::size_t>(slots * net->conv_channels()) * (width - 1) * 2);
      bytes += aligned(
          static_cast<std::size_t>(slots * net->value_heads * net->value_dim * net->key_dim) * 4);
    } else {
      const auto& attention = std::get<FullAttention>(layer.mixer);
      bytes += 2 * aligned(static_cast<std::size_t>(blocks * block_size * attention.kv_heads *
                                                    attention.head_dim) *
                           2);
    }
  }
  return bytes;
}

Result<ModelCache> create_model_cache(Backend& backend, DeviceArena& arena, const Model& model,
                                      std::int64_t slots, std::int64_t blocks,
                                      std::int64_t block_size) {
  if (slots <= 0) {
    return invalid("a cache needs at least one sequence slot");
  }
  ModelCache cache;
  cache.slots = slots;
  cache.blocks = blocks;
  cache.block_size = block_size;
  for (const DecoderLayer& layer : model.layers) {
    LayerCache layer_cache;
    COOKILLM_ASSIGN_OR_RETURN(layer_cache,
                              create_layer_cache(backend, arena, layer, slots, blocks, block_size));
    cache.layers.push_back(layer_cache);
  }
  return cache;
}

Status clear_sequence_state(Backend& backend, const ModelCache& cache, std::int64_t slot) {
  if (slot < 0 || slot >= cache.slots) {
    return invalid("slot " + std::to_string(slot) + " is outside the cache's " +
                   std::to_string(cache.slots));
  }
  for (const LayerCache& layer : cache.layers) {
    if (const auto* state = std::get_if<DeltaNetState>(&layer)) {
      for (const TensorView* view : {&state->conv, &state->recurrent}) {
        const std::size_t per_slot =
            static_cast<std::size_t>(view->nbytes()) / static_cast<std::size_t>(view->shape()[0]);
        COOKILLM_RETURN_IF_ERROR(backend.fill_zero(static_cast<std::byte*>(view->data()) +
                                                       static_cast<std::size_t>(slot) * per_slot,
                                                   per_slot));
      }
    }
  }
  return Status::ok();
}

Status model_head(Backend& backend, const TensorView& logits, const TensorView& hidden,
                  const TensorView& residual, const Model& model) {
  COOKILLM_RETURN_IF_ERROR(add_rms_norm(backend, hidden, residual, hidden, model.norm,
                                        static_cast<float>(model.config.rms_norm_eps)));
  return int8_linear(backend, logits, hidden, model.lm_head);
}

Status model_decode(Backend& backend, const TensorView& logits, const TensorView& ids,
                    const Model& model, const ModelCache& cache, const StepBatch& batch,
                    DeviceArena& scratch) {
  if (ids.rank() != 1) {
    return invalid("ids has shape " + ids.shape().to_string() + ", expected rank 1");
  }
  if (cache.layers.size() != model.layers.size()) {
    return invalid("the cache has " + std::to_string(cache.layers.size()) + " layers, the model " +
                   std::to_string(model.layers.size()));
  }
  const Dims rows({ids.shape()[0], model.hidden()});
  const DeviceArena::Mark before = scratch.mark();
  const Status status = [&]() -> Status {
    // The embeddings start as the first layer's input with a zero residual, which makes its fused
    // norm what vLLM computes for a missing residual: the residual becomes the embeddings and the
    // norm sees them unchanged.
    TensorView a;
    COOKILLM_ASSIGN_OR_RETURN(a, scratch_bf16(backend, scratch, rows));
    TensorView b;
    COOKILLM_ASSIGN_OR_RETURN(b, scratch_bf16(backend, scratch, rows));
    TensorView residual;
    COOKILLM_ASSIGN_OR_RETURN(residual, scratch_bf16(backend, scratch, rows));
    COOKILLM_RETURN_IF_ERROR(backend.fill_zero(residual.data(), residual.nbytes()));
    COOKILLM_RETURN_IF_ERROR(
        embed_int8(backend, a, ids, model.embed_table, model.embed_scales, model.embed_group_size));
    // Each layer reads one buffer and writes the other.
    for (std::size_t i = 0; i < model.layers.size(); ++i) {
      COOKILLM_RETURN_IF_ERROR(decoder_layer_decode(backend, b, residual, a, model.layers[i],
                                                    cache.layers[i], batch, scratch));
      std::swap(a, b);
    }
    return model_head(backend, logits, a, residual, model);
  }();
  // Work on the backend runs in order, so the intermediates are not reused before it is done.
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

std::size_t model_scratch_bytes(const Model& model, std::int64_t seqs) {
  // An upper bound: the three hidden-sized buffers of model_decode, one mixer output, the larger
  // of the MLP's and the mixers' intermediates, an allowance for alignment, and room for kernel
  // workspaces such as Marlin's reduction buffer.
  const TextConfig& c = model.config;
  const std::int64_t deltanet = 2 * c.linear_num_key_heads * c.linear_key_head_dim +
                                c.linear_num_value_heads * c.linear_value_head_dim;
  const std::int64_t attention = 4 * c.num_attention_heads * c.head_dim;
  const std::int64_t widest =
      std::max({std::int64_t{2} * c.intermediate_size, 4 * deltanet, 2 * attention});
  const auto per_seq = static_cast<std::size_t>(4 * c.hidden_size + widest) * 2;
  constexpr std::size_t kAllocations = 64;
  constexpr std::size_t kWorkspace = std::size_t{16} << 20;
  return aligned(per_seq * static_cast<std::size_t>(seqs)) + kAllocations * kAllocationAlignment +
         kWorkspace;
}

} // namespace cookillm
