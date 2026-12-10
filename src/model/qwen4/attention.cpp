#include "model/qwen4/attention.hpp"

#include "kernels/attention_f16kv.hpp"
#include "kernels/attention_prefill_f16kv.hpp"
#include "kernels/f32_activation.hpp"
#include "kernels/f32_norm_rope.hpp"
#include "kernels/kv_q4_0.hpp"
#include "kernels/q4_0.hpp"
#include "kernels/qsa_indexer.hpp"
#include "model/qwen4/state.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <string>

namespace cookillm::qwen4 {

std::size_t attention_scratch_bytes(const Backend& backend, const Attention& layer, std::int64_t n,
                                    std::int64_t capacity, const Config& config) {
  const std::int64_t d = config.head_dim;
  const std::int64_t width = qsa_selection_width(config.indexer_top_k, config.compress_ratio);
  // The query and gate, then the stacks of key, value and indexer products one after another, each
  // product reading x's q8_1 form.
  std::size_t most = linear_scratch_bytes(backend, layer.q, n, true);
  std::size_t stacks = 0;
  for (const Matrix& stack : layer.kv_index) {
    stacks += aligned_f32_bytes(Dims({n, stack.rows}));
    most = std::max(most, stacks + linear_scratch_bytes(backend, stack, n, true));
  }
  // Then, all held to the end: the normed query and key, the attended rows, the indexer's query,
  // selection, counts and workspace (select_positions), and the decode workspace. A long run's
  // prefill workspace and the output projection, which quantizes its input, come one at a time.
  const std::size_t held =
      aligned_f32_bytes(Dims({n, config.heads, d})) +
      aligned_f32_bytes(Dims({n, config.kv_heads, d})) +
      aligned_f32_bytes(Dims({n, config.heads, d})) +
      aligned_f32_bytes(Dims({n, config.indexer_heads, config.indexer_dim})) +
      aligned_bytes(DType::kI32, Dims({n, width})) + aligned_bytes(DType::kI32, Dims({n})) +
      aligned_bytes(DType::kU8,
                    Dims({qsa_select_workspace_bytes(n, capacity, config.compress_ratio)})) +
      aligned_bytes(DType::kU8, Dims({attention_decode_workspace_bytes(n, config.heads, d)}));
  const std::size_t run =
      layer.prefill && n >= kLongRunTokens
          ? aligned_bytes(DType::kU8,
                          Dims({attention_prefill_workspace_bytes(backend, n, width, capacity)}))
          : 0;
  most = std::max(most,
                  stacks + held + std::max(run, linear_scratch_bytes(backend, layer.o, n, false)));
  return aligned_f32_bytes(Dims({n, layer.q.rows})) + most;
}

Result<Attention> load_attention(Backend& backend, DeviceArena& arena,
                                 const GgufCheckpoint& checkpoint, int layer,
                                 const Config& config) {
  const std::string p = "blk." + std::to_string(layer) + ".";
  const std::int64_t q_width = static_cast<std::int64_t>(config.heads) * config.head_dim;
  const std::int64_t kv_width = static_cast<std::int64_t>(config.kv_heads) * config.head_dim;
  Attention a;
  COOKILLM_ASSIGN_OR_RETURN(a.q, load_matrix(backend, arena, checkpoint, p + "attn_q.weight",
                                             2 * q_width, config.hidden));
  const std::int64_t index_width =
      static_cast<std::int64_t>(config.indexer_heads) * config.indexer_dim;
  const std::vector<StackedPart> kv_index = {
      {p + "attn_k.weight", kv_width},
      {p + "attn_v.weight", kv_width},
      {p + "indexer.k_proj.weight", config.indexer_dim},
      {p + "indexer.q_proj.weight", index_width},
  };
  // Each run of consecutive parts of one type becomes a stack.
  std::size_t start = 0;
  while (start < kv_index.size()) {
    const GgufCheckpointTensor first = checkpoint.find(kv_index[start].name);
    if (first.info == nullptr) {
      return Status(StatusCode::kInvalidArgument,
                    "qwen4 weights: " + kv_index[start].name + " is missing");
    }
    std::size_t end = start + 1;
    while (end < kv_index.size()) {
      const GgufCheckpointTensor next = checkpoint.find(kv_index[end].name);
      if (next.info == nullptr || next.info->type != first.info->type) {
        break;
      }
      ++end;
    }
    Matrix stack;
    COOKILLM_ASSIGN_OR_RETURN(
        stack, load_stacked(backend, arena, checkpoint,
                            std::span<const StackedPart>(kv_index).subspan(start, end - start),
                            config.hidden));
    a.kv_index.push_back(std::move(stack));
    start = end;
  }
  COOKILLM_ASSIGN_OR_RETURN(a.o, load_matrix(backend, arena, checkpoint, p + "attn_output.weight",
                                             config.hidden, q_width));
  COOKILLM_ASSIGN_OR_RETURN(a.q_norm, load_f32(backend, arena, checkpoint, p + "attn_q_norm.weight",
                                               Dims({1, config.head_dim})));
  COOKILLM_ASSIGN_OR_RETURN(a.k_norm, load_f32(backend, arena, checkpoint, p + "attn_k_norm.weight",
                                               Dims({1, config.head_dim})));
  Indexer& ix = a.indexer;
  COOKILLM_ASSIGN_OR_RETURN(ix.q_norm,
                            load_f32(backend, arena, checkpoint, p + "indexer.q_norm.weight",
                                     Dims({1, config.indexer_dim})));
  COOKILLM_ASSIGN_OR_RETURN(ix.k_norm,
                            load_f32(backend, arena, checkpoint, p + "indexer.k_norm.weight",
                                     Dims({1, config.indexer_dim})));
  a.prefill = attention_prefill_supported(backend, config.heads, config.kv_heads, config.head_dim);
  return a;
}

namespace {

DType cache_dtype(KvFormat format) {
  return format == KvFormat::kQ4_0 ? DType::kU8 : DType::kF16;
}

// The last dimension of a cache of `values` values per key or head: values, or their q4_0 bytes.
std::int64_t cache_width(KvFormat format, std::int64_t values) {
  return format == KvFormat::kQ4_0 ? q4_0_bytes(values) : values;
}

Dims cache_shape(const Config& config, std::int64_t slots, std::int64_t capacity, KvFormat format) {
  return Dims({slots, capacity, config.kv_heads, cache_width(format, config.head_dim)});
}

Dims index_shape(const Config& config, std::int64_t slots, std::int64_t capacity, KvFormat format) {
  return Dims({slots, capacity, 2, cache_width(format, config.indexer_dim)});
}

} // namespace

Result<AttentionCache> create_attention_cache(Backend& backend, DeviceArena& arena,
                                              const Config& config, std::int64_t slots,
                                              std::int64_t capacity, KvFormat format) {
  // A sequence reads only the positions it wrote, so the cache needs no zeroing.
  const DType dtype = cache_dtype(format);
  AttentionCache c;
  COOKILLM_ASSIGN_OR_RETURN(
      c.k, allocate(backend, arena, dtype, cache_shape(config, slots, capacity, format)));
  COOKILLM_ASSIGN_OR_RETURN(
      c.v, allocate(backend, arena, dtype, cache_shape(config, slots, capacity, format)));
  COOKILLM_ASSIGN_OR_RETURN(
      c.index, allocate(backend, arena, dtype, index_shape(config, slots, capacity, format)));
  return c;
}

std::size_t attention_cache_bytes(const Config& config, std::int64_t slots, std::int64_t capacity,
                                  KvFormat format) {
  const DType dtype = cache_dtype(format);
  return 2 * aligned_bytes(dtype, cache_shape(config, slots, capacity, format)) +
         aligned_bytes(dtype, index_shape(config, slots, capacity, format));
}

namespace {

// The positions each row reads (I32 [n, width] and their counts, I32 [n]), into `scratch`: the
// indexer keys of the step's tokens (F32 [n, indexer_dim], rows spaced apart) go to the cache
// first, then their queries (F32 [n, indexer_heads, indexer_dim], heads spaced apart) pick.
Status select_positions(Backend& backend, DeviceArena& scratch, TensorView& selected,
                        TensorView& counts, const TensorView& keys, const TensorView& raw_query,
                        const Indexer& indexer, const AttentionCache& cache, const Step& step,
                        const Config& config) {
  const std::int64_t n = step.n;
  const std::int64_t dim = config.indexer_dim;
  COOKILLM_RETURN_IF_ERROR(qsa_write_keys(backend, cache.index, keys, step.slots, step.positions,
                                          indexer.k_norm, config.rms_eps, config.compress_ratio,
                                          config.rotary_dim, config.rope_base));
  TensorView query;
  COOKILLM_ASSIGN_OR_RETURN(
      query, allocate(backend, scratch, DType::kF32, Dims({n, config.indexer_heads, dim})));
  COOKILLM_RETURN_IF_ERROR(rms_norm_rope_f32(backend, query, raw_query, indexer.q_norm,
                                             config.rms_eps, step.positions, config.rotary_dim,
                                             config.rope_base));
  const std::int64_t width = qsa_selection_width(config.indexer_top_k, config.compress_ratio);
  COOKILLM_ASSIGN_OR_RETURN(selected, allocate(backend, scratch, DType::kI32, Dims({n, width})));
  COOKILLM_ASSIGN_OR_RETURN(counts, allocate(backend, scratch, DType::kI32, Dims({n})));
  TensorView workspace;
  COOKILLM_ASSIGN_OR_RETURN(workspace,
                            allocate(backend, scratch, DType::kU8,
                                     Dims({qsa_select_workspace_bytes(n, cache.index.shape()[1],
                                                                      config.compress_ratio)})));
  return qsa_select(backend, selected, counts, query, cache.index, step.slots, step.positions,
                    config.compress_ratio, config.indexer_top_k,
                    1.0f / std::sqrt(static_cast<float>(dim)), workspace);
}

} // namespace

Status attention_decode(Backend& backend, DeviceArena& scratch, const TensorView& out,
                        const TensorView& x, const TensorView& q8, const Attention& layer,
                        const AttentionCache& cache, const Step& step, const Config& config) {
  const std::int64_t n = step.n;
  const std::int64_t d = config.head_dim;
  const Device device = backend.device();
  const DeviceArena::Mark before = scratch.mark();
  const Status status = [&]() -> Status {
    TensorView q_full;
    COOKILLM_ASSIGN_OR_RETURN(q_full,
                              allocate(backend, scratch, DType::kF32, Dims({n, layer.q.rows})));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, q_full, x, layer.q, q8));
    // The key, value, indexer key and indexer query of each token, side by side in the rows of
    // each stack's product.
    struct Product {
      float* rows = nullptr;
      std::int64_t first = 0; // the column of all four products where this stack's starts
      std::int64_t width = 0;
    };
    std::vector<Product> products;
    std::int64_t first = 0;
    for (const Matrix& stack : layer.kv_index) {
      TensorView projected;
      COOKILLM_ASSIGN_OR_RETURN(projected,
                                allocate(backend, scratch, DType::kF32, Dims({n, stack.rows})));
      COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, projected, x, stack, q8));
      products.push_back({static_cast<float*>(projected.data()), first, stack.rows});
      first += stack.rows;
    }
    // Column `column` of all four products, as `shape` with the innermost strides `inner`: a view
    // into the stack's product that holds it. A product never spans two stacks.
    const auto view = [&](std::int64_t column, const Dims& shape,
                          std::vector<std::int64_t> inner) -> Result<TensorView> {
      for (const Product& product : products) {
        if (column >= product.first && column < product.first + product.width) {
          inner.insert(inner.begin(), product.width);
          Dims strides;
          COOKILLM_ASSIGN_OR_RETURN(strides, Dims::from(inner));
          return TensorView::strided(product.rows + (column - product.first), DType::kF32, shape,
                                     strides, device);
        }
      }
      return Status(StatusCode::kInvalidArgument, "attention: a product lies outside the stacks");
    };
    const std::int64_t kv_width = static_cast<std::int64_t>(config.kv_heads) * d;
    const Dims kv_heads({n, config.kv_heads, d});
    TensorView k_raw;
    COOKILLM_ASSIGN_OR_RETURN(k_raw, view(0, kv_heads, {d, 1}));
    TensorView v;
    COOKILLM_ASSIGN_OR_RETURN(v, view(kv_width, kv_heads, {d, 1}));
    const std::int64_t ix_dim = config.indexer_dim;
    TensorView index_keys;
    COOKILLM_ASSIGN_OR_RETURN(index_keys, view(2 * kv_width, Dims({n, ix_dim}), {1}));
    TensorView index_query;
    COOKILLM_ASSIGN_OR_RETURN(
        index_query,
        view(2 * kv_width + ix_dim, Dims({n, config.indexer_heads, ix_dim}), {ix_dim, 1}));

    // Each head's query values, then its gate values.
    const Dims heads({n, config.heads, d});
    const Dims head_strides({layer.q.rows, 2 * d, 1});
    TensorView q_raw;
    COOKILLM_ASSIGN_OR_RETURN(
        q_raw, TensorView::strided(q_full.data(), DType::kF32, heads, head_strides, device));
    TensorView gate;
    COOKILLM_ASSIGN_OR_RETURN(gate, TensorView::strided(static_cast<float*>(q_full.data()) + d,
                                                        DType::kF32, heads, head_strides, device));
    TensorView q;
    COOKILLM_ASSIGN_OR_RETURN(q, allocate(backend, scratch, DType::kF32, heads));
    COOKILLM_RETURN_IF_ERROR(rms_norm_rope_f32(backend, q, q_raw, layer.q_norm, config.rms_eps,
                                               step.positions, config.rotary_dim,
                                               config.rope_base));
    TensorView k;
    COOKILLM_ASSIGN_OR_RETURN(k, allocate(backend, scratch, DType::kF32, kv_heads));
    COOKILLM_RETURN_IF_ERROR(rms_norm_rope_f32(backend, k, k_raw, layer.k_norm, config.rms_eps,
                                               step.positions, config.rotary_dim,
                                               config.rope_base));
    const bool q4 = cache.k.dtype() == DType::kU8;
    if (q4) {
      COOKILLM_RETURN_IF_ERROR(rotate_heads_f32(backend, q, key_rotation_block(d)));
      COOKILLM_RETURN_IF_ERROR(
          write_kv_q4_0(backend, cache.k, cache.v, k, v, step.slots, step.positions));
    } else {
      COOKILLM_RETURN_IF_ERROR(
          write_kv_f16(backend, cache.k, cache.v, k, v, step.slots, step.positions));
    }

    TensorView attended;
    COOKILLM_ASSIGN_OR_RETURN(attended, allocate(backend, scratch, DType::kF32, heads));
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    TensorView selected;
    TensorView counts;
    COOKILLM_RETURN_IF_ERROR(select_positions(backend, scratch, selected, counts, index_keys,
                                              index_query, layer.indexer, cache, step, config));
    TensorView workspace;
    COOKILLM_ASSIGN_OR_RETURN(
        workspace, allocate(backend, scratch, DType::kU8,
                            Dims({attention_decode_workspace_bytes(n, config.heads, d)})));
    // Rows start to start + count - 1, by the decode kernel or, for a long run, the prefill kernel.
    const auto attend = [&](std::int64_t start, std::int64_t count, bool run) -> Status {
      if (count == 0) {
        return Status::ok();
      }
      TensorView rows_out, rows_q, rows_slots, rows_positions, rows_selected, rows_counts;
      COOKILLM_ASSIGN_OR_RETURN(rows_out, attended.narrow(0, start, count));
      COOKILLM_ASSIGN_OR_RETURN(rows_q, q.narrow(0, start, count));
      COOKILLM_ASSIGN_OR_RETURN(rows_slots, step.slots.narrow(0, start, count));
      COOKILLM_ASSIGN_OR_RETURN(rows_positions, step.positions.narrow(0, start, count));
      COOKILLM_ASSIGN_OR_RETURN(rows_selected, selected.narrow(0, start, count));
      COOKILLM_ASSIGN_OR_RETURN(rows_counts, counts.narrow(0, start, count));
      if (!run) {
        return (q4 ? attention_decode_q4kv : attention_decode_f16kv)(
            backend, rows_out, rows_q, cache.k, cache.v, rows_slots, rows_positions, scale,
            workspace, rows_selected, rows_counts);
      }
      const DeviceArena::Mark run_start = scratch.mark();
      const Status run_status = [&]() -> Status {
        const std::int64_t bytes = attention_prefill_workspace_bytes(
            backend, count, selected.shape()[1], cache.k.shape()[1]);
        TensorView run_workspace;
        COOKILLM_ASSIGN_OR_RETURN(run_workspace,
                                  allocate(backend, scratch, DType::kU8, Dims({bytes})));
        return (q4 ? attention_prefill_q4kv : attention_prefill_f16kv)(
            backend, rows_out, rows_q, cache.k, cache.v, rows_slots, rows_selected, rows_counts,
            scale, run_workspace);
      }();
      COOKILLM_RETURN_IF_ERROR(scratch.release_to(run_start));
      return run_status;
    };
    std::int64_t next = 0;
    if (layer.prefill) {
      for (const Run& run : step.long_runs) {
        COOKILLM_RETURN_IF_ERROR(attend(next, run.start - next, false));
        COOKILLM_RETURN_IF_ERROR(attend(run.start, run.count, true));
        next = run.start + run.count;
      }
    }
    COOKILLM_RETURN_IF_ERROR(attend(next, n - next, false));
    if (q4) {
      COOKILLM_RETURN_IF_ERROR(rotate_heads_f32(backend, attended, kValueRotationBlock));
    }
    COOKILLM_RETURN_IF_ERROR(sigmoid_mul_f32(backend, attended, attended, gate));
    TensorView flat;
    COOKILLM_ASSIGN_OR_RETURN(flat, TensorView::contiguous(attended.data(), DType::kF32,
                                                           Dims({n, config.heads * d}), device));
    return linear(backend, scratch, out, flat, layer.o);
  }();
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

} // namespace cookillm::qwen4
