#include "model/qwen4/model.hpp"

#include "core/allocator.hpp"
#include "kernels/attention_f16kv.hpp"
#include "kernels/embedding.hpp"
#include "kernels/ggml_matvec.hpp"
#include "kernels/hyper_connection.hpp"
#include "kernels/row_gather.hpp"
#include "model/qwen4/state.hpp"

#include <algorithm>
#include <cstddef>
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

// The bytes a weight tensor takes in the arena, with the zeros after it. A stack takes its zeros
// once, so this bounds it.
std::size_t matrix_bytes(const GgufTensorInfo& info) {
  return aligned(static_cast<std::size_t>(info.nbytes) +
                 static_cast<std::size_t>(
                     padding_bytes(info.type, static_cast<std::int64_t>(info.dims.at(0)))));
}

// Whether load_model() copies the tensor `name`, and the bytes it takes in the arena.
std::size_t loaded_bytes(const GgufTensorInfo& info, const Config& config) {
  const std::string_view name = info.name;
  if (name.starts_with("blk.")) {
    const std::size_t dot = name.find('.', 4);
    const int layer = std::stoi(std::string(name.substr(4, dot - 4)));
    const std::string_view rest = name.substr(dot + 1);
    // The multi-token prediction block is not loaded.
    if (layer >= config.layers) {
      return 0;
    }
    if (rest.starts_with("ple_") && config.ngram.layer != layer) {
      return 0;
    }
    // The n-gram convolution is widened to F32 on load.
    if (rest == "ple_conv1d.weight" && info.type == GgmlType::kBF16) {
      return aligned(static_cast<std::size_t>(info.elements()) * sizeof(float));
    }
    return matrix_bytes(info);
  }
  if (name == "token_embd.weight" || name == "output.weight" || name.starts_with("output_hc_")) {
    return matrix_bytes(info);
  }
  return 0;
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

std::size_t cache_bytes(const Config& config, std::int64_t slots, std::int64_t capacity,
                        KvFormat format) {
  std::size_t total = 0;
  for (const bool recurrent : config.recurrent) {
    total += recurrent ? deltanet_state_bytes(config, slots)
                       : attention_cache_bytes(config, slots, capacity, format);
  }
  if (config.ngram.layer >= 0) {
    total += ngram_state_bytes(config, slots);
  }
  return total;
}

Result<Cache> create_cache(Backend& backend, DeviceArena& arena, const Config& config,
                           std::int64_t slots, std::int64_t capacity, KvFormat format) {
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
      COOKILLM_ASSIGN_OR_RETURN(
          kv, create_attention_cache(backend, arena, config, slots, capacity, format));
      cache.attention.emplace_back(kv);
      cache.deltanet.emplace_back();
    }
  }
  if (config.ngram.layer >= 0) {
    COOKILLM_ASSIGN_OR_RETURN(cache.ngram, create_ngram_state(backend, arena, config, slots));
  }
  return cache;
}

std::size_t state_history_bytes(const Config& config, std::int64_t rows) {
  std::size_t total = 0;
  for (const bool recurrent : config.recurrent) {
    total += recurrent ? deltanet_state_bytes(config, rows) : 0;
  }
  if (config.ngram.layer >= 0) {
    total += ngram_state_bytes(config, rows);
  }
  return total;
}

Result<StateHistory> create_state_history(Backend& backend, DeviceArena& arena,
                                          const Config& config, std::int64_t rows) {
  if (rows <= 0) {
    return invalid("a state history needs at least one row");
  }
  StateHistory history;
  history.rows = rows;
  for (const bool recurrent : config.recurrent) {
    if (recurrent) {
      DeltaNetState state;
      COOKILLM_ASSIGN_OR_RETURN(state, create_deltanet_state(backend, arena, config, rows));
      history.deltanet.emplace_back(state);
    } else {
      history.deltanet.emplace_back();
    }
  }
  if (config.ngram.layer >= 0) {
    COOKILLM_ASSIGN_OR_RETURN(history.ngram, create_ngram_state(backend, arena, config, rows));
  }
  return history;
}

namespace {

// state[slot] = saved[row]: the per-slot values of one, contiguous in both.
Status restore_tensor(Backend& backend, const TensorView& state, const TensorView& saved,
                      std::int64_t slot, std::int64_t row) {
  const std::int64_t bytes = state.nbytes() / state.shape()[0];
  return backend.copy_on_device(static_cast<std::byte*>(state.data()) + slot * bytes,
                                static_cast<const std::byte*>(saved.data()) + row * bytes,
                                static_cast<std::size_t>(bytes));
}

} // namespace

Status restore_row(Backend& backend, const Cache& cache, const StateHistory& history,
                   std::int64_t slot, std::int64_t row) {
  if (slot < 0 || slot >= cache.slots) {
    return invalid("slot " + std::to_string(slot) + " is outside the cache");
  }
  if (row < 0 || row >= history.rows) {
    return invalid("row " + std::to_string(row) + " is outside the state history");
  }
  for (std::size_t il = 0; il < cache.deltanet.size(); ++il) {
    if (cache.deltanet[il]) {
      const DeltaNetState& state = *cache.deltanet[il];
      const DeltaNetState& saved = *history.deltanet[il];
      COOKILLM_RETURN_IF_ERROR(restore_tensor(backend, state.conv, saved.conv, slot, row));
      COOKILLM_RETURN_IF_ERROR(
          restore_tensor(backend, state.recurrent, saved.recurrent, slot, row));
    }
  }
  if (cache.ngram) {
    COOKILLM_RETURN_IF_ERROR(
        restore_tensor(backend, cache.ngram->conv, history.ngram->conv, slot, row));
  }
  return Status::ok();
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

namespace {

// The largest workspace any one product of a step of n rows takes.
std::int64_t products_workspace_bytes(const Backend& backend, const Model& model, std::int64_t n) {
  const std::int64_t slots = model.config.experts_used;
  std::int64_t most = 0;
  const auto mixer = [&](const Mixer& m) {
    most = std::max({most, linear_workspace_bytes(backend, m.down, n),
                     linear_workspace_bytes(backend, m.up, n)});
  };
  for (const Layer& layer : model.layers) {
    mixer(layer.attn_mixer);
    mixer(layer.ffn_mixer);
    if (layer.recurrent) {
      const DeltaNet& d = layer.deltanet;
      most = std::max({most, linear_workspace_bytes(backend, d.qkvz, n),
                       linear_workspace_bytes(backend, d.beta_alpha, n),
                       linear_workspace_bytes(backend, d.out, n)});
    } else {
      const Attention& a = layer.attention;
      most = std::max(most, attention_linear_workspace_bytes(backend, a, n));
    }
    const Moe& m = layer.moe;
    most = std::max({most, linear_workspace_bytes(backend, m.router, n),
                     expert_swiglu_linear_workspace_bytes(backend, m.gate, m.up, n, slots),
                     expert_linear_workspace_bytes(backend, m.down, n, slots),
                     linear_workspace_bytes(backend, m.shared_router, n),
                     swiglu_linear_workspace_bytes(backend, m.shared_gate, m.shared_up, n),
                     linear_workspace_bytes(backend, m.shared_down, n)});
  }
  if (model.ngram) {
    most = std::max({most, linear_workspace_bytes(backend, model.ngram->key, n),
                     linear_workspace_bytes(backend, model.ngram->value, n)});
  }
  mixer(model.head_mixer);
  return std::max(most, linear_workspace_bytes(backend, model.output, n));
}

} // namespace

std::size_t scratch_bytes(const Backend& backend, const Model& model, std::int64_t n,
                          std::int64_t capacity) {
  const Config& config = model.config;
  // A bound on what the largest block holds at once: the mixer's normed streams and gate, or the
  // experts' gate, up and down outputs with their q8_1 forms, each a few times the
  // hyper-connection width per token, with an allocation's alignment for each of the few dozen
  // tensors a block allocates. Attention adds its workspace of partial sums, and the streams normed
  // for the next mixer, with their q8_1 form, are held across each block.
  const auto hc_width = static_cast<std::size_t>(config.hc) * config.hidden;
  const auto expert_width =
      static_cast<std::size_t>(config.experts_used) * (2 * config.expert_ffn + config.hidden);
  const std::size_t per_row =
      4 * sizeof(float) *
      (4 * hc_width + 2 * expert_width + static_cast<std::size_t>(config.conv_channels()) +
       static_cast<std::size_t>(config.value_width()));
  const auto attention_workspace =
      static_cast<std::size_t>(attention_decode_workspace_bytes(1, config.heads, config.head_dim));
  const std::size_t normed =
      hc_width * sizeof(float) + hc_width / 32 * static_cast<std::size_t>(kQ8_1BlockBytes);
  return static_cast<std::size_t>(n) *
             (per_row + attention_workspace + normed + indexer_scratch_bytes(config, capacity)) +
         static_cast<std::size_t>(products_workspace_bytes(backend, model, n)) +
         std::max(deltanet_workspace_bytes(config, n),
                  attention_prefill_scratch_bytes(backend, config, n, capacity)) +
         64 * kAllocationAlignment;
}

Result<HostStep> prepare_step(std::span<const StepRow> rows, const Model& model,
                              const Cache& cache) {
  const Config& config = model.config;
  HostStep host;
  // Each row's n-gram table rows, all asked for before any is read (prefetch_ngram_rows).
  std::vector<std::int32_t> table_rows;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const StepRow& row = rows[i];
    // A slot's rows form one run: adjacent, at consecutive positions. The stateful kernels take
    // the rows in order and read a run's earlier rows from the step itself.
    const bool continues = i > 0 && rows[i - 1].slot == row.slot;
    if (continues && row.position != rows[i - 1].position + 1) {
      return invalid("slot " + std::to_string(row.slot) + " has rows at positions " +
                     std::to_string(rows[i - 1].position) + " and " + std::to_string(row.position) +
                     " in a row");
    }
    for (std::size_t j = 0; !continues && j + 1 < i; ++j) {
      if (rows[j].slot == row.slot) {
        return invalid("slot " + std::to_string(row.slot) + " has rows apart from each other");
      }
    }
    if (row.slot < 0 || row.slot >= cache.slots) {
      return invalid("slot " + std::to_string(row.slot) + " is outside the cache");
    }
    if (row.position < 0 || row.position >= cache.capacity) {
      return invalid("position " + std::to_string(row.position) + " is outside the cache");
    }
    if (row.token < 0 || row.token >= model.vocab()) {
      return invalid("token " + std::to_string(row.token) + " is outside the vocabulary");
    }
    host.tokens.push_back(row.token);
    host.slots.push_back(row.slot);
    host.positions.push_back(row.position);
    if (row.logits) {
      host.outputs.push_back(static_cast<std::int32_t>(i));
    }
    if (model.ngram) {
      const std::vector<std::int32_t> own = ngram_rows(row.token, row.history, config.ngram);
      table_rows.insert(table_rows.end(), own.begin(), own.end());
    }
  }
  if (model.ngram && !rows.empty()) {
    COOKILLM_RETURN_IF_ERROR(prefetch_ngram_rows(table_rows, *model.ngram, config.ngram));
    const std::vector<float> e = ngram_embedding(table_rows, *model.ngram, config.ngram);
    host.ngram.insert(host.ngram.end(), e.begin(), e.end());
  }
  host.long_runs = find_long_runs(host.slots);
  return host;
}

std::size_t step_input_bytes(const Config& config, std::int64_t n) {
  const auto rows = static_cast<std::size_t>(n);
  std::size_t total = 4 * aligned(rows * sizeof(std::int32_t));
  if (config.ngram.layer >= 0) {
    total += aligned(rows * static_cast<std::size_t>(config.ngram.width()) * sizeof(float));
  }
  return total;
}

Result<StepInputs> allocate_step_inputs(Backend& backend, DeviceArena& arena, const Config& config,
                                        std::int64_t n) {
  StepInputs inputs;
  COOKILLM_ASSIGN_OR_RETURN(inputs.tokens, allocate(backend, arena, DType::kI32, Dims({n})));
  COOKILLM_ASSIGN_OR_RETURN(inputs.slots, allocate(backend, arena, DType::kI32, Dims({n})));
  COOKILLM_ASSIGN_OR_RETURN(inputs.positions, allocate(backend, arena, DType::kI32, Dims({n})));
  COOKILLM_ASSIGN_OR_RETURN(inputs.outputs, allocate(backend, arena, DType::kI32, Dims({n})));
  if (config.ngram.layer >= 0) {
    COOKILLM_ASSIGN_OR_RETURN(
        inputs.ngram, allocate(backend, arena, DType::kF32, Dims({n, config.ngram.width()})));
  }
  return inputs;
}

Status upload_step(Backend& backend, const HostStep& host, const StepInputs& inputs) {
  const std::size_t n = host.tokens.size();
  if (inputs.tokens.rank() != 1 || static_cast<std::size_t>(inputs.tokens.shape()[0]) < n ||
      static_cast<std::size_t>(inputs.outputs.numel()) < host.outputs.size() ||
      (!host.ngram.empty() && static_cast<std::size_t>(inputs.ngram.numel()) < host.ngram.size())) {
    return invalid("the step inputs hold fewer rows than the step");
  }
  const std::size_t bytes = n * sizeof(std::int32_t);
  COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(inputs.tokens.data(), host.tokens.data(), bytes));
  COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(inputs.slots.data(), host.slots.data(), bytes));
  COOKILLM_RETURN_IF_ERROR(
      backend.copy_to_device(inputs.positions.data(), host.positions.data(), bytes));
  COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(inputs.outputs.data(), host.outputs.data(),
                                                  host.outputs.size() * sizeof(std::int32_t)));
  if (!host.ngram.empty()) {
    COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(inputs.ngram.data(), host.ngram.data(),
                                                    host.ngram.size() * sizeof(float)));
  }
  return Status::ok();
}

Status enqueue_step(Backend& backend, DeviceArena& scratch, const TensorView& logits,
                    const StepInputs& inputs, std::span<const Run> long_runs, const Model& model,
                    const Cache& cache, const TensorView& streams_out,
                    const StateHistory* history) {
  const Config& config = model.config;
  const std::int64_t n = inputs.tokens.rank() == 1 ? inputs.tokens.shape()[0] : 0;
  const std::int64_t k = inputs.outputs.rank() == 1 ? inputs.outputs.shape()[0] : -1;
  if (n == 0 || k < 0 || k > n || logits.dtype() != DType::kF32 ||
      logits.shape() != Dims({k, model.vocab()}) || inputs.slots.shape() != Dims({n}) ||
      inputs.positions.shape() != Dims({n}) ||
      (model.ngram && inputs.ngram.shape() != Dims({n, config.ngram.width()}))) {
    return invalid(
        "the step inputs must hold n rows and k <= n output rows, and logits be F32 [k, " +
        std::to_string(model.vocab()) + "]");
  }
  if (history != nullptr && (n > history->rows || !long_runs.empty())) {
    return invalid("a step that keeps each row's state has at most " +
                   std::to_string(history->rows) + " rows and no long run");
  }
  const bool own_streams = streams_out.rank() != 0;
  if (own_streams &&
      (streams_out.dtype() != DType::kF32 || !streams_out.is_contiguous() ||
       streams_out.shape() != Dims({n, static_cast<std::int64_t>(config.hc) * config.hidden}))) {
    return invalid("streams must be a contiguous F32 [n, hc * hidden] tensor");
  }
  std::int64_t next_row = 0;
  for (const Run& run : long_runs) {
    if (run.start < next_row || run.count < kLongRunTokens || run.start + run.count > n) {
      return invalid("the long runs must be in order, apart, within the step's " +
                     std::to_string(n) + " rows and of at least " + std::to_string(kLongRunTokens) +
                     " rows each");
    }
    next_row = run.start + run.count;
  }
  const DeviceArena::Mark before = scratch.mark();
  const Status status = [&]() -> Status {
    Step step;
    step.n = n;
    step.slots = inputs.slots;
    step.positions = inputs.positions;
    step.long_runs = long_runs;

    const Dims hidden({n, config.hidden});
    TensorView x;
    COOKILLM_ASSIGN_OR_RETURN(x, allocate(backend, scratch, DType::kF32, hidden));
    COOKILLM_RETURN_IF_ERROR(embed_bf16_f32(backend, x, inputs.tokens, model.embed));
    TensorView streams;
    if (own_streams) {
      COOKILLM_ASSIGN_OR_RETURN(streams, TensorView::contiguous(streams_out.data(), DType::kF32,
                                                                Dims({n, config.hc, config.hidden}),
                                                                backend.device()));
    } else {
      COOKILLM_ASSIGN_OR_RETURN(
          streams, allocate(backend, scratch, DType::kF32, Dims({n, config.hc, config.hidden})));
    }
    COOKILLM_RETURN_IF_ERROR(hc_expand(backend, streams, x));

    TensorView block;
    COOKILLM_ASSIGN_OR_RETURN(block, allocate(backend, scratch, DType::kF32, hidden));
    TensorView inject;
    COOKILLM_ASSIGN_OR_RETURN(inject,
                              allocate(backend, scratch, DType::kF32, Dims({n, config.hc})));

    // After each block the residual update runs with the norm of the mixer that reads the streams
    // next, unless the n-gram embedding changes the streams in between.
    NormedStreams normed;
    COOKILLM_ASSIGN_OR_RETURN(normed, allocate_normed(backend, scratch, n, config));
    bool streams_normed = false;
    // The head reads only the output rows: they are taken from the streams after the last block.
    const auto next_mixer = [&](int il) -> const Mixer* {
      if (il + 1 == config.layers || (model.ngram && il + 1 == config.ngram.layer)) {
        return nullptr;
      }
      return &model.layers[static_cast<std::size_t>(il + 1)].attn_mixer;
    };

    for (int il = 0; il < config.layers; ++il) {
      const Layer& layer = model.layers[static_cast<std::size_t>(il)];
      if (model.ngram && il == config.ngram.layer) {
        COOKILLM_RETURN_IF_ERROR(ngram_decode(backend, scratch, streams, inputs.ngram, *model.ngram,
                                              *cache.ngram, step, config,
                                              history != nullptr ? &*history->ngram : nullptr));
      }
      if (!streams_normed) {
        COOKILLM_RETURN_IF_ERROR(norm_streams(backend, normed, streams, layer.attn_mixer, config));
      }

      const DeviceArena::Mark layer_start = scratch.mark();
      TensorView q8;
      COOKILLM_ASSIGN_OR_RETURN(q8, allocate_q8(backend, scratch, n, config.hidden));
      COOKILLM_RETURN_IF_ERROR(
          mix(backend, scratch, x, q8, inject, normed, layer.attn_mixer, config));
      if (layer.recurrent) {
        COOKILLM_RETURN_IF_ERROR(deltanet_decode(
            backend, scratch, block, x, q8, layer.deltanet,
            *cache.deltanet[static_cast<std::size_t>(il)], step, config,
            history != nullptr ? &*history->deltanet[static_cast<std::size_t>(il)] : nullptr));
      } else {
        COOKILLM_RETURN_IF_ERROR(attention_decode(backend, scratch, block, x, q8, layer.attention,
                                                  *cache.attention[static_cast<std::size_t>(il)],
                                                  step, config));
      }
      COOKILLM_RETURN_IF_ERROR(
          combine_and_norm(backend, normed, streams, block, inject, layer.ffn_mixer, config));
      COOKILLM_RETURN_IF_ERROR(scratch.release_to(layer_start));

      COOKILLM_ASSIGN_OR_RETURN(q8, allocate_q8(backend, scratch, n, config.hidden));
      COOKILLM_RETURN_IF_ERROR(
          mix(backend, scratch, x, q8, inject, normed, layer.ffn_mixer, config));
      COOKILLM_RETURN_IF_ERROR(moe_decode(backend, scratch, block, x, q8, layer.moe, step, config));
      const Mixer* next = next_mixer(il);
      streams_normed = next != nullptr;
      COOKILLM_RETURN_IF_ERROR(
          next != nullptr ? combine_and_norm(backend, normed, streams, block, inject, *next, config)
                          : hc_combine(backend, streams, block, inject));
      COOKILLM_RETURN_IF_ERROR(scratch.release_to(layer_start));
    }

    if (k == 0) {
      return Status::ok();
    }
    TensorView picked;
    COOKILLM_ASSIGN_OR_RETURN(
        picked, allocate(backend, scratch, DType::kF32, Dims({k, config.hc, config.hidden})));
    const std::int64_t hc_width = static_cast<std::int64_t>(config.hc) * config.hidden;
    TensorView streams_flat;
    COOKILLM_ASSIGN_OR_RETURN(
        streams_flat,
        TensorView::contiguous(streams.data(), DType::kF32, Dims({n, hc_width}), backend.device()));
    TensorView picked_flat;
    COOKILLM_ASSIGN_OR_RETURN(
        picked_flat,
        TensorView::contiguous(picked.data(), DType::kF32, Dims({k, hc_width}), backend.device()));
    COOKILLM_RETURN_IF_ERROR(gather_rows_f32(backend, picked_flat, streams_flat, inputs.outputs));
    NormedStreams head;
    COOKILLM_ASSIGN_OR_RETURN(head, allocate_normed(backend, scratch, k, config));
    COOKILLM_RETURN_IF_ERROR(norm_streams(backend, head, picked, model.head_mixer, config));
    TensorView mixed;
    COOKILLM_ASSIGN_OR_RETURN(mixed,
                              allocate(backend, scratch, DType::kF32, Dims({k, config.hidden})));
    TensorView q8;
    if (model.output.quantized()) {
      COOKILLM_ASSIGN_OR_RETURN(q8, allocate_q8(backend, scratch, k, config.hidden));
    }
    COOKILLM_RETURN_IF_ERROR(
        mix(backend, scratch, mixed, q8, TensorView(), head, model.head_mixer, config));
    return linear(backend, scratch, logits, mixed, model.output, q8);
  }();
  // Work on the backend runs in order: the next user of this memory runs after this step.
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

Status decode(Backend& backend, DeviceArena& scratch, const TensorView& logits,
              std::span<const StepRow> rows, const Model& model, const Cache& cache) {
  if (rows.empty()) {
    return Status::ok();
  }
  HostStep host;
  COOKILLM_ASSIGN_OR_RETURN(host, prepare_step(rows, model, cache));
  const DeviceArena::Mark before = scratch.mark();
  const Status status = [&]() -> Status {
    StepInputs inputs;
    COOKILLM_ASSIGN_OR_RETURN(inputs, allocate_step_inputs(backend, scratch, model.config,
                                                           static_cast<std::int64_t>(rows.size())));
    COOKILLM_ASSIGN_OR_RETURN(
        inputs.outputs,
        TensorView::contiguous(inputs.outputs.data(), DType::kI32,
                               Dims({static_cast<std::int64_t>(host.outputs.size())}),
                               backend.device()));
    COOKILLM_RETURN_IF_ERROR(upload_step(backend, host, inputs));
    return enqueue_step(backend, scratch, logits, inputs, host.long_runs, model, cache);
  }();
  // `host` is read by the copies until the backend is done.
  const Status synced = backend.synchronize();
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  COOKILLM_RETURN_IF_ERROR(status);
  return synced;
}

} // namespace cookillm::qwen4
