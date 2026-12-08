#include "model/qwen4/model.hpp"

#include "core/allocator.hpp"
#include "kernels/embedding.hpp"
#include "kernels/hyper_connection.hpp"
#include "model/qwen4/state.hpp"

#include <string>
#include <string_view>

namespace cookillm::qwen4 {
namespace {

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "qwen4: " + what);
}

std::size_t aligned(std::size_t bytes) {
  return (bytes + kAllocationAlignment - 1) / kAllocationAlignment * kAllocationAlignment;
}

// Whether load_model() copies the tensor `name`, and the bytes it takes in the arena.
std::size_t loaded_bytes(const GgufTensorInfo& info, const Config& config) {
  const std::string_view name = info.name;
  if (name.starts_with("blk.")) {
    const std::size_t dot = name.find('.', 4);
    const int layer = std::stoi(std::string(name.substr(4, dot - 4)));
    const std::string_view rest = name.substr(dot + 1);
    // The multi-token prediction block and the indexer are not loaded.
    if (layer >= config.layers || rest.starts_with("indexer.")) {
      return 0;
    }
    if (rest.starts_with("ple_") && config.ngram.layer != layer) {
      return 0;
    }
    // The n-gram convolution is widened to F32 on load.
    if (rest == "ple_conv1d.weight" && info.type == GgmlType::kBF16) {
      return aligned(static_cast<std::size_t>(info.elements()) * sizeof(float));
    }
    return aligned(static_cast<std::size_t>(info.nbytes));
  }
  if (name == "token_embd.weight" || name == "output.weight" || name.starts_with("output_hc_")) {
    return aligned(static_cast<std::size_t>(info.nbytes));
  }
  return 0;
}

Result<TensorView> upload_i32(Backend& backend, DeviceArena& scratch,
                              const std::vector<std::int32_t>& values) {
  TensorView view;
  COOKILLM_ASSIGN_OR_RETURN(view, allocate(backend, scratch, DType::kI32,
                                           Dims({static_cast<std::int64_t>(values.size())})));
  COOKILLM_RETURN_IF_ERROR(
      backend.copy_to_device(view.data(), values.data(), values.size() * sizeof(std::int32_t)));
  return view;
}

} // namespace

Result<std::size_t> model_weight_bytes(const GgufCheckpoint& checkpoint, const Config& config) {
  std::size_t total = 0;
  for (const GgufCheckpointTensor& tensor : checkpoint.tensors()) {
    total += loaded_bytes(*tensor.info, config);
  }
  return total;
}

Result<Model> load_model(Backend& backend, DeviceArena& weights, const GgufCheckpoint& checkpoint,
                         const Config& config,
                         const std::function<void(int loaded, int total)>& on_layer) {
  Model model;
  model.config = config;
  const GgufCheckpointTensor embed = checkpoint.find("token_embd.weight");
  if (embed.info == nullptr || embed.info->type != GgmlType::kBF16 ||
      embed.info->dims.size() != 2 ||
      embed.info->dims[0] != static_cast<std::uint64_t>(config.hidden)) {
    return invalid("token_embd.weight must be a BF16 [hidden, vocab] tensor");
  }
  model.config.vocab = static_cast<int>(embed.info->dims[1]);
  Matrix embed_matrix;
  COOKILLM_ASSIGN_OR_RETURN(embed_matrix,
                            load_matrix(backend, weights, checkpoint, "token_embd.weight",
                                        model.config.vocab, config.hidden));
  model.embed = embed_matrix.data;

  for (int il = 0; il < config.layers; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    Layer layer;
    layer.recurrent = config.recurrent[static_cast<std::size_t>(il)];
    COOKILLM_ASSIGN_OR_RETURN(
        layer.attn_mixer, load_mixer(backend, weights, checkpoint, p + "hc_attn", config, true));
    COOKILLM_ASSIGN_OR_RETURN(layer.ffn_mixer,
                              load_mixer(backend, weights, checkpoint, p + "hc_ffn", config, true));
    if (layer.recurrent) {
      COOKILLM_ASSIGN_OR_RETURN(layer.deltanet,
                                load_deltanet(backend, weights, checkpoint, il, config));
    } else {
      COOKILLM_ASSIGN_OR_RETURN(layer.attention,
                                load_attention(backend, weights, checkpoint, il, config));
    }
    COOKILLM_ASSIGN_OR_RETURN(layer.moe, load_moe(backend, weights, checkpoint, il, config));
    model.layers.push_back(std::move(layer));
    if (on_layer) {
      on_layer(il + 1, config.layers);
    }
  }
  if (config.ngram.layer >= 0) {
    COOKILLM_ASSIGN_OR_RETURN(model.ngram, load_ngram(backend, weights, checkpoint, config));
  }
  COOKILLM_ASSIGN_OR_RETURN(model.head_mixer,
                            load_mixer(backend, weights, checkpoint, "output_hc", config, false));
  COOKILLM_ASSIGN_OR_RETURN(model.output, load_matrix(backend, weights, checkpoint, "output.weight",
                                                      model.config.vocab, config.hidden));
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());
  return model;
}

std::size_t cache_bytes(const Config& config, std::int64_t slots, std::int64_t capacity) {
  std::size_t total = 0;
  for (const bool recurrent : config.recurrent) {
    total += recurrent ? deltanet_state_bytes(config, slots)
                       : attention_cache_bytes(config, slots, capacity);
  }
  if (config.ngram.layer >= 0) {
    total += ngram_state_bytes(config, slots);
  }
  return total;
}

Result<Cache> create_cache(Backend& backend, DeviceArena& arena, const Config& config,
                           std::int64_t slots, std::int64_t capacity) {
  if (slots <= 0 || capacity <= 0) {
    return invalid("a cache needs at least one slot and one position");
  }
  Cache cache;
  cache.slots = slots;
  cache.capacity = capacity;
  for (const bool recurrent : config.recurrent) {
    if (recurrent) {
      DeltaNetState state;
      COOKILLM_ASSIGN_OR_RETURN(state, create_deltanet_state(backend, arena, config, slots));
      cache.deltanet.emplace_back(state);
      cache.attention.emplace_back();
    } else {
      AttentionCache kv;
      COOKILLM_ASSIGN_OR_RETURN(kv,
                                create_attention_cache(backend, arena, config, slots, capacity));
      cache.attention.emplace_back(kv);
      cache.deltanet.emplace_back();
    }
  }
  if (config.ngram.layer >= 0) {
    COOKILLM_ASSIGN_OR_RETURN(cache.ngram, create_ngram_state(backend, arena, config, slots));
  }
  return cache;
}

Status clear_slot(Backend& backend, const Cache& cache, std::int64_t slot) {
  if (slot < 0 || slot >= cache.slots) {
    return invalid("slot " + std::to_string(slot) + " is outside the cache");
  }
  for (const std::optional<DeltaNetState>& state : cache.deltanet) {
    if (state) {
      COOKILLM_RETURN_IF_ERROR(zero_slot(backend, state->conv, slot));
      COOKILLM_RETURN_IF_ERROR(zero_slot(backend, state->recurrent, slot));
    }
  }
  if (cache.ngram) {
    COOKILLM_RETURN_IF_ERROR(zero_slot(backend, cache.ngram->conv, slot));
  }
  return Status::ok();
}

std::size_t scratch_bytes(const Config& config, std::int64_t n) {
  // The logits, then a bound on what the largest block holds at once: the mixer's normed streams
  // and gate, or the experts' gate, up and down outputs with their q8_1 forms, each a few times
  // the hyper-connection width per token, with an allocation's alignment for each of the few
  // dozen tensors a block allocates.
  const auto hc_width = static_cast<std::size_t>(config.hc) * config.hidden;
  const auto expert_width =
      static_cast<std::size_t>(config.experts_used) * (2 * config.expert_ffn + config.hidden);
  const std::size_t per_row =
      4 * sizeof(float) *
      (4 * hc_width + 2 * expert_width + static_cast<std::size_t>(config.conv_channels()) +
       static_cast<std::size_t>(config.value_width()));
  return aligned(static_cast<std::size_t>(n) * static_cast<std::size_t>(config.vocab) *
                 sizeof(float)) +
         static_cast<std::size_t>(n) * per_row + 64 * kAllocationAlignment;
}

Status decode(Backend& backend, DeviceArena& scratch, const TensorView& logits,
              std::span<const StepRow> rows, const Model& model, const Cache& cache) {
  const Config& config = model.config;
  const auto n = static_cast<std::int64_t>(rows.size());
  if (n == 0) {
    return Status::ok();
  }
  if (logits.dtype() != DType::kF32 || logits.shape() != Dims({n, model.vocab()})) {
    return invalid("logits must be F32 [" + std::to_string(n) + ", " +
                   std::to_string(model.vocab()) + "]");
  }
  std::vector<std::int32_t> tokens;
  std::vector<std::int32_t> slots;
  std::vector<std::int32_t> positions;
  for (const StepRow& row : rows) {
    if (row.slot < 0 || row.slot >= cache.slots) {
      return invalid("slot " + std::to_string(row.slot) + " is outside the cache");
    }
    if (row.position < 0 || row.position >= cache.capacity) {
      return invalid("position " + std::to_string(row.position) + " is outside the cache");
    }
    if (row.position >= max_dense_tokens(config)) {
      return invalid("position " + std::to_string(row.position) +
                     " is past the tokens attention reads without the indexer selection");
    }
    if (row.token < 0 || row.token >= model.vocab()) {
      return invalid("token " + std::to_string(row.token) + " is outside the vocabulary");
    }
    tokens.push_back(row.token);
    slots.push_back(row.slot);
    positions.push_back(row.position);
  }

  const Device device = backend.device();
  const DeviceArena::Mark before = scratch.mark();
  // Host memory the copies read stays alive until the backend is done with it, below.
  std::vector<float> ngram_input;
  const Status status = [&]() -> Status {
    Step step;
    step.n = n;
    TensorView ids;
    COOKILLM_ASSIGN_OR_RETURN(ids, upload_i32(backend, scratch, tokens));
    COOKILLM_ASSIGN_OR_RETURN(step.slots, upload_i32(backend, scratch, slots));
    COOKILLM_ASSIGN_OR_RETURN(step.positions, upload_i32(backend, scratch, positions));

    const Dims hidden({n, config.hidden});
    TensorView x;
    COOKILLM_ASSIGN_OR_RETURN(x, allocate(backend, scratch, DType::kF32, hidden));
    COOKILLM_RETURN_IF_ERROR(embed_bf16_f32(backend, x, ids, model.embed));
    TensorView streams;
    COOKILLM_ASSIGN_OR_RETURN(
        streams, allocate(backend, scratch, DType::kF32, Dims({n, config.hc, config.hidden})));
    COOKILLM_RETURN_IF_ERROR(hc_expand(backend, streams, x));

    TensorView block;
    COOKILLM_ASSIGN_OR_RETURN(block, allocate(backend, scratch, DType::kF32, hidden));
    TensorView inject;
    COOKILLM_ASSIGN_OR_RETURN(inject,
                              allocate(backend, scratch, DType::kF32, Dims({n, config.hc})));

    for (int il = 0; il < config.layers; ++il) {
      const Layer& layer = model.layers[static_cast<std::size_t>(il)];
      if (il == config.ngram.layer) {
        for (const StepRow& row : rows) {
          const std::vector<std::int32_t> table_rows =
              ngram_rows(row.token, row.history, config.ngram);
          const std::vector<float> e = ngram_embedding(table_rows, *model.ngram, config.ngram);
          ngram_input.insert(ngram_input.end(), e.begin(), e.end());
        }
        TensorView embedding;
        COOKILLM_ASSIGN_OR_RETURN(
            embedding, allocate(backend, scratch, DType::kF32, Dims({n, config.ngram.width()})));
        COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(embedding.data(), ngram_input.data(),
                                                        ngram_input.size() * sizeof(float)));
        COOKILLM_RETURN_IF_ERROR(ngram_decode(backend, scratch, streams, embedding, *model.ngram,
                                              *cache.ngram, step, config));
      }

      const DeviceArena::Mark layer_start = scratch.mark();
      COOKILLM_RETURN_IF_ERROR(mix(backend, scratch, x, inject, streams, layer.attn_mixer, config));
      TensorView q8;
      COOKILLM_ASSIGN_OR_RETURN(q8, quantize(backend, scratch, x));
      if (layer.recurrent) {
        COOKILLM_RETURN_IF_ERROR(deltanet_decode(backend, scratch, block, x, q8, layer.deltanet,
                                                 *cache.deltanet[static_cast<std::size_t>(il)],
                                                 step, config));
      } else {
        COOKILLM_RETURN_IF_ERROR(attention_decode(backend, scratch, block, x, q8, layer.attention,
                                                  *cache.attention[static_cast<std::size_t>(il)],
                                                  step, config));
      }
      COOKILLM_RETURN_IF_ERROR(hc_combine(backend, streams, block, inject));
      COOKILLM_RETURN_IF_ERROR(scratch.release_to(layer_start));

      COOKILLM_RETURN_IF_ERROR(mix(backend, scratch, x, inject, streams, layer.ffn_mixer, config));
      COOKILLM_ASSIGN_OR_RETURN(q8, quantize(backend, scratch, x));
      COOKILLM_RETURN_IF_ERROR(moe_decode(backend, scratch, block, x, q8, layer.moe, step, config));
      COOKILLM_RETURN_IF_ERROR(hc_combine(backend, streams, block, inject));
      COOKILLM_RETURN_IF_ERROR(scratch.release_to(layer_start));
    }

    COOKILLM_RETURN_IF_ERROR(
        mix(backend, scratch, x, TensorView(), streams, model.head_mixer, config));
    TensorView out;
    COOKILLM_ASSIGN_OR_RETURN(
        out, TensorView::contiguous(logits.data(), DType::kF32, logits.shape(), device));
    return linear(backend, scratch, out, x, model.output);
  }();
  const Status synced = backend.synchronize();
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  COOKILLM_RETURN_IF_ERROR(status);
  return synced;
}

} // namespace cookillm::qwen4
