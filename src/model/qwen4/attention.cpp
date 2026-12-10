#include "model/qwen4/attention.hpp"

#include "kernels/attention_f16kv.hpp"
#include "kernels/f32_activation.hpp"
#include "kernels/f32_norm.hpp"
#include "kernels/f32_rope.hpp"
#include "kernels/qsa_indexer.hpp"
#include "model/qwen4/state.hpp"

#include <cmath>
#include <string>

namespace cookillm::qwen4 {

std::size_t indexer_scratch_bytes(const Config& config, std::int64_t capacity) {
  const auto floats = static_cast<std::size_t>(config.indexer_dim) * (1 + config.indexer_heads);
  const auto selection = static_cast<std::size_t>(
      qsa_selection_width(config.indexer_top_k, config.compress_ratio) + 1);
  return (floats + selection) * sizeof(float) +
         static_cast<std::size_t>(qsa_select_workspace_bytes(1, capacity, config.compress_ratio));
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
  COOKILLM_ASSIGN_OR_RETURN(
      a.k, load_matrix(backend, arena, checkpoint, p + "attn_k.weight", kv_width, config.hidden));
  COOKILLM_ASSIGN_OR_RETURN(
      a.v, load_matrix(backend, arena, checkpoint, p + "attn_v.weight", kv_width, config.hidden));
  COOKILLM_ASSIGN_OR_RETURN(a.o, load_matrix(backend, arena, checkpoint, p + "attn_output.weight",
                                             config.hidden, q_width));
  COOKILLM_ASSIGN_OR_RETURN(a.q_norm, load_f32(backend, arena, checkpoint, p + "attn_q_norm.weight",
                                               Dims({1, config.head_dim})));
  COOKILLM_ASSIGN_OR_RETURN(a.k_norm, load_f32(backend, arena, checkpoint, p + "attn_k_norm.weight",
                                               Dims({1, config.head_dim})));
  const std::int64_t index_width =
      static_cast<std::int64_t>(config.indexer_heads) * config.indexer_dim;
  Indexer& ix = a.indexer;
  COOKILLM_ASSIGN_OR_RETURN(ix.q,
                            load_matrix(backend, arena, checkpoint, p + "indexer.q_proj.weight",
                                        index_width, config.hidden));
  COOKILLM_ASSIGN_OR_RETURN(ix.k,
                            load_matrix(backend, arena, checkpoint, p + "indexer.k_proj.weight",
                                        config.indexer_dim, config.hidden));
  COOKILLM_ASSIGN_OR_RETURN(ix.q_norm,
                            load_f32(backend, arena, checkpoint, p + "indexer.q_norm.weight",
                                     Dims({1, config.indexer_dim})));
  COOKILLM_ASSIGN_OR_RETURN(ix.k_norm,
                            load_f32(backend, arena, checkpoint, p + "indexer.k_norm.weight",
                                     Dims({1, config.indexer_dim})));
  return a;
}

namespace {

Dims cache_shape(const Config& config, std::int64_t slots, std::int64_t capacity) {
  return Dims({slots, capacity, config.kv_heads, config.head_dim});
}

Dims index_shape(const Config& config, std::int64_t slots, std::int64_t capacity) {
  return Dims({slots, capacity, 2, config.indexer_dim});
}

} // namespace

Result<AttentionCache> create_attention_cache(Backend& backend, DeviceArena& arena,
                                              const Config& config, std::int64_t slots,
                                              std::int64_t capacity) {
  // A sequence reads only the positions it wrote, so the cache needs no zeroing.
  AttentionCache c;
  COOKILLM_ASSIGN_OR_RETURN(
      c.k, allocate(backend, arena, DType::kF16, cache_shape(config, slots, capacity)));
  COOKILLM_ASSIGN_OR_RETURN(
      c.v, allocate(backend, arena, DType::kF16, cache_shape(config, slots, capacity)));
  COOKILLM_ASSIGN_OR_RETURN(
      c.index, allocate(backend, arena, DType::kF16, index_shape(config, slots, capacity)));
  return c;
}

std::size_t attention_cache_bytes(const Config& config, std::int64_t slots, std::int64_t capacity) {
  return 2 * aligned_bytes(DType::kF16, cache_shape(config, slots, capacity)) +
         aligned_bytes(DType::kF16, index_shape(config, slots, capacity));
}

namespace {

// The positions each row reads (I32 [n, width] and their counts, I32 [n]), into `scratch`: the
// indexer keys of the step's tokens go to the cache first, then their queries pick the blocks.
Status select_positions(Backend& backend, DeviceArena& scratch, TensorView& selected,
                        TensorView& counts, const TensorView& x, const Indexer& indexer,
                        const AttentionCache& cache, const Step& step, const Config& config) {
  const std::int64_t n = step.n;
  const std::int64_t dim = config.indexer_dim;
  TensorView keys;
  COOKILLM_ASSIGN_OR_RETURN(keys, allocate(backend, scratch, DType::kF32, Dims({n, dim})));
  COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, keys, x, indexer.k));
  COOKILLM_RETURN_IF_ERROR(qsa_write_keys(backend, cache.index, keys, step.slots, step.positions,
                                          indexer.k_norm, config.rms_eps, config.compress_ratio,
                                          config.rotary_dim, config.rope_base));
  TensorView query;
  COOKILLM_ASSIGN_OR_RETURN(
      query, allocate(backend, scratch, DType::kF32, Dims({n, config.indexer_heads, dim})));
  TensorView query_flat;
  COOKILLM_ASSIGN_OR_RETURN(
      query_flat, TensorView::contiguous(query.data(), DType::kF32,
                                         Dims({n, config.indexer_heads * dim}), backend.device()));
  COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, query_flat, x, indexer.q));
  COOKILLM_RETURN_IF_ERROR(rms_norm_f32(backend, query, query, indexer.q_norm, config.rms_eps));
  COOKILLM_RETURN_IF_ERROR(
      rope_neox_f32(backend, query, step.positions, config.rotary_dim, config.rope_base));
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
    const Dims kv_heads({n, config.kv_heads, d});
    TensorView k;
    COOKILLM_ASSIGN_OR_RETURN(k, allocate(backend, scratch, DType::kF32, kv_heads));
    TensorView v;
    COOKILLM_ASSIGN_OR_RETURN(v, allocate(backend, scratch, DType::kF32, kv_heads));
    TensorView k_flat;
    COOKILLM_ASSIGN_OR_RETURN(
        k_flat,
        TensorView::contiguous(k.data(), DType::kF32, Dims({n, config.kv_heads * d}), device));
    TensorView v_flat;
    COOKILLM_ASSIGN_OR_RETURN(
        v_flat,
        TensorView::contiguous(v.data(), DType::kF32, Dims({n, config.kv_heads * d}), device));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, k_flat, x, layer.k, q8));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, v_flat, x, layer.v, q8));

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
    COOKILLM_RETURN_IF_ERROR(rms_norm_f32(backend, q, q_raw, layer.q_norm, config.rms_eps));
    COOKILLM_RETURN_IF_ERROR(rms_norm_f32(backend, k, k, layer.k_norm, config.rms_eps));
    COOKILLM_RETURN_IF_ERROR(
        rope_neox_f32(backend, q, step.positions, config.rotary_dim, config.rope_base));
    COOKILLM_RETURN_IF_ERROR(
        rope_neox_f32(backend, k, step.positions, config.rotary_dim, config.rope_base));
    COOKILLM_RETURN_IF_ERROR(
        write_kv_f16(backend, cache.k, cache.v, k, v, step.slots, step.positions));

    TensorView attended;
    COOKILLM_ASSIGN_OR_RETURN(attended, allocate(backend, scratch, DType::kF32, heads));
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    TensorView selected;
    TensorView counts;
    COOKILLM_RETURN_IF_ERROR(select_positions(backend, scratch, selected, counts, x, layer.indexer,
                                              cache, step, config));
    TensorView workspace;
    COOKILLM_ASSIGN_OR_RETURN(
        workspace, allocate(backend, scratch, DType::kU8,
                            Dims({attention_decode_workspace_bytes(n, config.heads, d)})));
    COOKILLM_RETURN_IF_ERROR(attention_decode_f16kv(backend, attended, q, cache.k, cache.v,
                                                    step.slots, step.positions, scale, workspace,
                                                    selected, counts));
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
