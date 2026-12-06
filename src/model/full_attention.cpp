#include "model/full_attention.hpp"

#include "kernels/attention.hpp"
#include "kernels/elementwise.hpp"
#include "kernels/norm.hpp"
#include "model/mlp.hpp"
#include "model/weights.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

namespace cookillm {
namespace {

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "full_attention: " + what);
}

// Memory from `scratch` viewed as BF16 of `shape`.
Result<TensorView> scratch_bf16(Backend& backend, DeviceArena& scratch, Dims shape) {
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(data, scratch.allocate(static_cast<std::size_t>(shape.product()) * 2));
  return TensorView::contiguous(data, DType::kBF16, shape, backend.device());
}

} // namespace

Result<RopeTable> rope_table_for(const TextConfig& config) {
  RopeParams params;
  params.rotary_dim = config.rotary_dim();
  params.theta = config.rope.theta;
  const auto& section = config.rope.mrope_section;
  if (!section.empty()) {
    if (section.size() != 3) {
      return invalid("mrope_section has " + std::to_string(section.size()) + " entries, not 3");
    }
    if (!config.rope.mrope_interleaved) {
      return invalid("only interleaved mrope sections are supported");
    }
    for (std::size_t i = 0; i < 3; ++i) {
      params.mrope_section[i] = section[i];
    }
  }
  return make_rope_table(params);
}

Result<FullAttention> load_full_attention(Backend& backend, DeviceArena& weights,
                                          DeviceArena& staging, const ShardedCheckpoint& checkpoint,
                                          const std::string& prefix, const TextConfig& config) {
  FullAttention a;
  a.heads = config.num_attention_heads;
  a.kv_heads = config.num_key_value_heads;
  a.head_dim = config.head_dim;
  a.eps = static_cast<float>(config.rms_norm_eps);
  if (!config.attn_output_gate) {
    return invalid("layers without an output gate are not supported");
  }
  COOKILLM_ASSIGN_OR_RETURN(a.rope, rope_table_for(config));
  for (const auto& [linear, name] :
       {std::pair{&a.q_proj, ".q_proj"}, std::pair{&a.k_proj, ".k_proj"},
        std::pair{&a.v_proj, ".v_proj"}, std::pair{&a.o_proj, ".o_proj"}}) {
    COOKILLM_ASSIGN_OR_RETURN(
        *linear, load_int4_linear(backend, weights, staging, checkpoint, prefix + name));
  }
  COOKILLM_ASSIGN_OR_RETURN(a.q_norm,
                            upload_tensor(backend, weights, checkpoint, prefix + ".q_norm.weight"));
  COOKILLM_ASSIGN_OR_RETURN(a.k_norm,
                            upload_tensor(backend, weights, checkpoint, prefix + ".k_norm.weight"));
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());

  const std::int64_t hidden = config.hidden_size;
  const std::int64_t q_width = a.heads * a.head_dim;
  const std::int64_t kv_width = a.kv_heads * a.head_dim;
  if (a.q_proj.in_features != hidden || a.q_proj.out_features != 2 * q_width ||
      a.k_proj.out_features != kv_width || a.v_proj.out_features != kv_width ||
      a.o_proj.in_features != q_width || a.o_proj.out_features != hidden ||
      a.q_norm.shape() != Dims({a.head_dim}) || a.k_norm.shape() != Dims({a.head_dim}) ||
      a.q_norm.dtype() != DType::kBF16 || a.k_norm.dtype() != DType::kBF16) {
    return invalid("tensors under " + prefix + " do not match the config's shapes");
  }
  return a;
}

Result<KvCacheLayer> create_kv_cache_layer(Backend& backend, DeviceArena& arena,
                                           const FullAttention& attention, std::int64_t blocks,
                                           std::int64_t block_size) {
  if (blocks <= 0 || block_size <= 0) {
    return invalid("a cache needs at least one block of at least one token");
  }
  const Dims shape({blocks, block_size, attention.kv_heads, attention.head_dim});
  const auto bytes = static_cast<std::size_t>(shape.product()) * 2;
  // Zeroed, so a slot read before it is written holds zeros rather than old memory.
  const std::vector<std::uint8_t> zeros(bytes, 0);
  KvCacheLayer cache;
  for (TensorView* view : {&cache.k, &cache.v}) {
    void* data = nullptr;
    COOKILLM_ASSIGN_OR_RETURN(data, arena.allocate(bytes));
    COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(data, zeros.data(), bytes));
    COOKILLM_ASSIGN_OR_RETURN(*view,
                              TensorView::contiguous(data, DType::kBF16, shape, backend.device()));
  }
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());
  return cache;
}

Result<AttentionProjections> full_attention_project(Backend& backend, const TensorView& in,
                                                    const FullAttention& a,
                                                    const TensorView& positions,
                                                    DeviceArena& scratch) {
  if (in.rank() != 2) {
    return invalid("in has shape " + in.shape().to_string() + ", expected rank 2");
  }
  const std::int64_t seqs = in.shape()[0];
  const std::int64_t q_width = a.heads * a.head_dim;
  const std::int64_t kv_width = a.kv_heads * a.head_dim;

  TensorView q_gate;
  COOKILLM_ASSIGN_OR_RETURN(q_gate, scratch_bf16(backend, scratch, Dims({seqs, 2 * q_width})));
  TensorView k_raw;
  COOKILLM_ASSIGN_OR_RETURN(k_raw, scratch_bf16(backend, scratch, Dims({seqs, kv_width})));
  AttentionProjections p;
  COOKILLM_ASSIGN_OR_RETURN(p.v,
                            scratch_bf16(backend, scratch, Dims({seqs, a.kv_heads, a.head_dim})));
  TensorView v_rows;
  COOKILLM_ASSIGN_OR_RETURN(
      v_rows,
      TensorView::contiguous(p.v.data(), DType::kBF16, Dims({seqs, kv_width}), backend.device()));
  COOKILLM_RETURN_IF_ERROR(int4_linear(backend, q_gate, in, a.q_proj, scratch));
  COOKILLM_RETURN_IF_ERROR(int4_linear(backend, k_raw, in, a.k_proj, scratch));
  COOKILLM_RETURN_IF_ERROR(int4_linear(backend, v_rows, in, a.v_proj, scratch));

  // q_proj's output holds, per head, head_dim query values and then head_dim gate values: as
  // [seqs * heads, 2 * head_dim] rows, the query is the first half and the gate the second.
  const std::int64_t head_rows = seqs * a.heads;
  TensorView query_rows;
  COOKILLM_ASSIGN_OR_RETURN(
      query_rows, TensorView::strided(q_gate.data(), DType::kBF16, Dims({head_rows, a.head_dim}),
                                      Dims({2 * a.head_dim, 1}), backend.device()));
  COOKILLM_ASSIGN_OR_RETURN(
      p.gate, TensorView::strided(static_cast<std::uint16_t*>(q_gate.data()) + a.head_dim,
                                  DType::kBF16, Dims({head_rows, a.head_dim}),
                                  Dims({2 * a.head_dim, 1}), backend.device()));

  COOKILLM_ASSIGN_OR_RETURN(p.q, scratch_bf16(backend, scratch, Dims({seqs, a.heads, a.head_dim})));
  COOKILLM_ASSIGN_OR_RETURN(p.k,
                            scratch_bf16(backend, scratch, Dims({seqs, a.kv_heads, a.head_dim})));
  TensorView q_rows;
  COOKILLM_ASSIGN_OR_RETURN(q_rows, TensorView::contiguous(p.q.data(), DType::kBF16,
                                                           Dims({head_rows, a.head_dim}),
                                                           backend.device()));
  const Dims kv_rows_shape({seqs * a.kv_heads, a.head_dim});
  TensorView k_raw_rows;
  COOKILLM_ASSIGN_OR_RETURN(k_raw_rows, TensorView::contiguous(k_raw.data(), DType::kBF16,
                                                               kv_rows_shape, backend.device()));
  TensorView k_rows;
  COOKILLM_ASSIGN_OR_RETURN(
      k_rows, TensorView::contiguous(p.k.data(), DType::kBF16, kv_rows_shape, backend.device()));
  COOKILLM_RETURN_IF_ERROR(rms_norm(backend, q_rows, query_rows, a.q_norm, a.eps));
  COOKILLM_RETURN_IF_ERROR(rms_norm(backend, k_rows, k_raw_rows, a.k_norm, a.eps));
  COOKILLM_RETURN_IF_ERROR(apply_rope(backend, p.q, positions, a.rope));
  COOKILLM_RETURN_IF_ERROR(apply_rope(backend, p.k, positions, a.rope));
  return p;
}

Status full_attention_attend(Backend& backend, const TensorView& gated,
                             const AttentionProjections& p, const FullAttention& a,
                             const KvCacheLayer& cache, const DecodeBatch& batch) {
  if (gated.rank() != 3) {
    return invalid("gated has shape " + gated.shape().to_string() + ", expected rank 3");
  }
  COOKILLM_RETURN_IF_ERROR(write_kv_cache(backend, cache.k, cache.v, p.k, p.v, batch.slots));
  const float scale = 1.0f / std::sqrt(static_cast<float>(a.head_dim));
  COOKILLM_RETURN_IF_ERROR(paged_attention_decode(backend, gated, p.q, cache.k, cache.v,
                                                  batch.block_tables, batch.context_lens, scale));
  TensorView rows;
  COOKILLM_ASSIGN_OR_RETURN(rows,
                            TensorView::contiguous(gated.data(), DType::kBF16,
                                                   Dims({gated.shape()[0] * a.heads, a.head_dim}),
                                                   backend.device()));
  return sigmoid_gate_mul(backend, rows, rows, p.gate);
}

Status full_attention_output(Backend& backend, const TensorView& out, const TensorView& gated,
                             const FullAttention& a, DeviceArena& scratch) {
  if (gated.rank() != 3) {
    return invalid("gated has shape " + gated.shape().to_string() + ", expected rank 3");
  }
  TensorView rows;
  COOKILLM_ASSIGN_OR_RETURN(rows,
                            TensorView::contiguous(gated.data(), DType::kBF16,
                                                   Dims({gated.shape()[0], a.heads * a.head_dim}),
                                                   backend.device()));
  return int4_linear(backend, out, rows, a.o_proj, scratch);
}

Status full_attention_decode(Backend& backend, const TensorView& out, const TensorView& in,
                             const FullAttention& attention, const KvCacheLayer& cache,
                             const DecodeBatch& batch, DeviceArena& scratch) {
  const DeviceArena::Mark before = scratch.mark();
  const Status status = [&]() -> Status {
    AttentionProjections projections;
    COOKILLM_ASSIGN_OR_RETURN(
        projections, full_attention_project(backend, in, attention, batch.positions, scratch));
    TensorView gated;
    COOKILLM_ASSIGN_OR_RETURN(
        gated,
        scratch_bf16(backend, scratch, Dims({in.shape()[0], attention.heads, attention.head_dim})));
    COOKILLM_RETURN_IF_ERROR(
        full_attention_attend(backend, gated, projections, attention, cache, batch));
    return full_attention_output(backend, out, gated, attention, scratch);
  }();
  // Work on the backend runs in order, so the intermediates are not reused before it is done.
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

} // namespace cookillm
