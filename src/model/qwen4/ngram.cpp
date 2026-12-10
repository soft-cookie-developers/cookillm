#include "model/qwen4/ngram.hpp"

#include "core/half.hpp"
#include "kernels/f32_norm.hpp"
#include "kernels/ngram_embedding.hpp"
#include "model/qwen4/state.hpp"

#include <algorithm>
#include <cstring>
#include <string>

namespace cookillm::qwen4 {
namespace {

constexpr const char* kTableName = "per_layer_token_embd.weight";

Dims conv_state_shape(const Config& config, std::int64_t slots) {
  return Dims({slots, static_cast<std::int64_t>(config.hc) * config.hidden,
               static_cast<std::int64_t>(config.ngram.conv_kernel - 1) * config.ngram.ngram_size});
}

} // namespace

Result<Ngram> load_ngram(Backend& backend, DeviceArena& arena, const GgufCheckpoint& checkpoint,
                         const Config& config) {
  const NgramConfig& nc = config.ngram;
  const std::string p = "blk." + std::to_string(nc.layer) + ".";
  const std::int64_t streams = static_cast<std::int64_t>(config.hc) * config.hidden;
  const Dims per_stream({config.hc, config.hidden});
  Ngram g;
  COOKILLM_ASSIGN_OR_RETURN(
      g.key, load_matrix(backend, arena, checkpoint, p + "ple_key.weight", streams, nc.width()));
  COOKILLM_ASSIGN_OR_RETURN(g.value, load_matrix(backend, arena, checkpoint, p + "ple_value.weight",
                                                 config.hidden, nc.width()));
  COOKILLM_ASSIGN_OR_RETURN(
      g.norm_key, load_f32(backend, arena, checkpoint, p + "ple_norm_key.weight", per_stream));
  COOKILLM_ASSIGN_OR_RETURN(
      g.norm_query, load_f32(backend, arena, checkpoint, p + "ple_norm_query.weight", per_stream));
  COOKILLM_ASSIGN_OR_RETURN(
      g.norm_conv, load_f32(backend, arena, checkpoint, p + "ple_norm_conv.weight", per_stream));
  COOKILLM_ASSIGN_OR_RETURN(g.conv, load_f32(backend, arena, checkpoint, p + "ple_conv1d.weight",
                                             Dims({streams, nc.conv_kernel})));

  const GgufCheckpointTensor table = checkpoint.find(kTableName);
  if (table.info == nullptr) {
    return Status(StatusCode::kNotFound,
                  std::string("qwen4 weights: checkpoint has no ") + kTableName);
  }
  if (table.info->type != GgmlType::kBF16 || table.info->dims.size() != 2 ||
      table.info->dims[0] != static_cast<std::uint64_t>(nc.head_dim)) {
    return Status(StatusCode::kInvalidArgument, std::string("qwen4 weights: ") + kTableName +
                                                    " must be BF16 rows of " +
                                                    std::to_string(nc.head_dim));
  }
  g.table = table.shard->data(*table.info);
  g.table_file = &table.shard->mapping();
  g.table_rows = static_cast<std::int64_t>(table.info->dims[1]);
  for (int h = 0; h < nc.heads(); ++h) {
    const auto end = static_cast<std::int64_t>(nc.head_offsets[static_cast<std::size_t>(h)]) +
                     nc.head_vocab_sizes[static_cast<std::size_t>(h)];
    if (end > g.table_rows) {
      return Status(StatusCode::kInvalidArgument, std::string("qwen4 weights: ") + kTableName +
                                                      " has too few rows for head " +
                                                      std::to_string(h));
    }
  }
  return g;
}

Result<NgramState> create_ngram_state(Backend& backend, DeviceArena& arena, const Config& config,
                                      std::int64_t slots) {
  NgramState s;
  COOKILLM_ASSIGN_OR_RETURN(s.conv, zeroed_f32(backend, arena, conv_state_shape(config, slots)));
  return s;
}

std::size_t ngram_state_bytes(const Config& config, std::int64_t slots) {
  return aligned_f32_bytes(conv_state_shape(config, slots));
}

std::vector<std::int32_t> ngram_rows(std::int32_t token, std::span<const std::int32_t> history,
                                     const NgramConfig& config) {
  const auto n_gram = static_cast<std::size_t>(config.ngram_size);
  std::vector<std::uint64_t> ctx(n_gram);
  ctx[0] = static_cast<std::uint64_t>(token);
  bool cut = false;
  for (std::size_t s = 1; s < n_gram; ++s) {
    const bool present = s <= history.size();
    const std::int32_t previous = present ? history[history.size() - s] : config.eos_token;
    cut = cut || !present || previous < 0 || previous == config.eos_token;
    ctx[s] = static_cast<std::uint64_t>(cut ? config.eos_token : previous);
  }
  std::vector<std::int32_t> rows;
  rows.reserve(static_cast<std::size_t>(config.heads()));
  for (std::size_t n = 2; n <= n_gram; ++n) {
    std::uint64_t mixed = ctx[0] * config.multipliers[0];
    for (std::size_t j = 1; j < n; ++j) {
      mixed ^= ctx[j] * config.multipliers[j];
    }
    for (int g = 0; g < config.heads_per_ngram; ++g) {
      const auto h =
          (n - 2) * static_cast<std::size_t>(config.heads_per_ngram) + static_cast<std::size_t>(g);
      rows.push_back(
          static_cast<std::int32_t>(mixed % config.head_vocab_sizes[h] + config.head_offsets[h]));
    }
  }
  return rows;
}

const MappedFile* ngram_table_file(const GgufCheckpoint& checkpoint) {
  const GgufCheckpointTensor table = checkpoint.find(kTableName);
  return table.info == nullptr ? nullptr : &table.shard->mapping();
}

Status prefetch_ngram_rows(std::span<const std::int32_t> rows, const Ngram& layer,
                           const NgramConfig& config) {
  const auto row_bytes = static_cast<std::size_t>(config.head_dim) * 2;
  std::vector<std::span<const std::byte>> ranges;
  ranges.reserve(rows.size());
  for (const std::int32_t row : rows) {
    ranges.push_back(layer.table.subspan(static_cast<std::size_t>(row) * row_bytes, row_bytes));
  }
  return layer.table_file->will_need(ranges);
}

std::vector<float> ngram_embedding(std::span<const std::int32_t> rows, const Ngram& layer,
                                   const NgramConfig& config) {
  const auto dim = static_cast<std::size_t>(config.head_dim);
  std::vector<float> out(rows.size() * dim);
  for (std::size_t h = 0; h < rows.size(); ++h) {
    const std::byte* row = layer.table.data() + static_cast<std::size_t>(rows[h]) * dim * 2;
    for (std::size_t i = 0; i < dim; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, row + 2 * i, 2);
      out[h * dim + i] = bf16_bits_to_float(bits);
    }
  }
  return out;
}

std::size_t ngram_scratch_bytes(const Backend& backend, const Ngram& layer, std::int64_t n,
                                const Config& config) {
  // The key, then the value, then the query and the gated sum; key and value quantize the
  // embedding themselves.
  const std::size_t per_stream = aligned_f32_bytes(Dims({n, config.hc, config.hidden}));
  const std::size_t value =
      aligned_f32_bytes(Dims({n, config.hidden})) +
      std::max(linear_scratch_bytes(backend, layer.value, n, false), 2 * per_stream);
  return per_stream + std::max(linear_scratch_bytes(backend, layer.key, n, false), value);
}

Status ngram_decode(Backend& backend, DeviceArena& scratch, const TensorView& streams,
                    const TensorView& embedding, const Ngram& layer, const NgramState& state,
                    const Step& step, const Config& config, const NgramState* after) {
  const std::int64_t n = step.n;
  const std::int64_t width = static_cast<std::int64_t>(config.hc) * config.hidden;
  const Device device = backend.device();
  const DeviceArena::Mark before = scratch.mark();
  const Status status = [&]() -> Status {
    const Dims per_stream({n, config.hc, config.hidden});
    TensorView key;
    COOKILLM_ASSIGN_OR_RETURN(key, allocate(backend, scratch, DType::kF32, per_stream));
    TensorView key_flat;
    COOKILLM_ASSIGN_OR_RETURN(
        key_flat, TensorView::contiguous(key.data(), DType::kF32, Dims({n, width}), device));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, key_flat, embedding, layer.key));
    TensorView value;
    COOKILLM_ASSIGN_OR_RETURN(value,
                              allocate(backend, scratch, DType::kF32, Dims({n, config.hidden})));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, value, embedding, layer.value));
    COOKILLM_RETURN_IF_ERROR(rms_norm_f32(backend, key, key, layer.norm_key, config.rms_eps));
    TensorView query;
    COOKILLM_ASSIGN_OR_RETURN(query, allocate(backend, scratch, DType::kF32, per_stream));
    COOKILLM_RETURN_IF_ERROR(
        rms_norm_f32(backend, query, streams, layer.norm_query, config.rms_eps));
    TensorView gated;
    COOKILLM_ASSIGN_OR_RETURN(gated, allocate(backend, scratch, DType::kF32, per_stream));
    COOKILLM_RETURN_IF_ERROR(ngram_gate(backend, gated, key, query, value));
    // The query is no longer needed; its memory takes the convolution input.
    COOKILLM_RETURN_IF_ERROR(rms_norm_f32(backend, query, gated, layer.norm_conv, config.rms_eps));
    const Dims flat({n, width});
    TensorView streams_flat;
    COOKILLM_ASSIGN_OR_RETURN(streams_flat,
                              TensorView::contiguous(streams.data(), DType::kF32, flat, device));
    TensorView gated_flat;
    COOKILLM_ASSIGN_OR_RETURN(gated_flat,
                              TensorView::contiguous(gated.data(), DType::kF32, flat, device));
    TensorView conv_in;
    COOKILLM_ASSIGN_OR_RETURN(conv_in,
                              TensorView::contiguous(query.data(), DType::kF32, flat, device));
    TensorView conv_after;
    if (after != nullptr) {
      COOKILLM_ASSIGN_OR_RETURN(conv_after, after->conv.narrow(0, 0, n));
    }
    return ngram_conv_add(backend, streams_flat, gated_flat, conv_in, state.conv, layer.conv,
                          config.ngram.ngram_size, step.slots, conv_after);
  }();
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

} // namespace cookillm::qwen4
