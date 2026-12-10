#include "model/qwen4/mtp.hpp"

#include "core/allocator.hpp"
#include "kernels/embedding.hpp"
#include "kernels/f32_norm.hpp"
#include "kernels/hyper_connection.hpp"
#include "kernels/row_gather.hpp"
#include "model/qwen4/state.hpp"

#include <algorithm>
#include <string>
#include <string_view>

namespace cookillm::qwen4 {
namespace {

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, what);
}

std::string prefix(const Config& config) {
  return "blk." + std::to_string(config.layers) + ".";
}

// A contiguous view of the same memory with another shape.
Result<TensorView> reshaped(const TensorView& view, const Dims& shape, const Backend& backend) {
  return TensorView::contiguous(view.data(), view.dtype(), shape, backend.device());
}

} // namespace

bool has_mtp(const GgufCheckpoint& checkpoint, const Config& config) {
  return checkpoint.find(prefix(config) + "nextn.eh_proj.weight").info != nullptr;
}

std::size_t mtp_weight_bytes(const GgufCheckpoint& checkpoint, const Config& config) {
  const std::string p = prefix(config);
  std::size_t total = 0;
  for (const GgufCheckpointTensor& tensor : checkpoint.tensors()) {
    if (std::string_view(tensor.info->name).starts_with(p)) {
      total += static_cast<std::size_t>(tensor.info->nbytes) +
               static_cast<std::size_t>(padding_bytes(
                   tensor.info->type, static_cast<std::int64_t>(tensor.info->dims.at(0)))) +
               2 * kAllocationAlignment;
    }
  }
  return total;
}

Result<Mtp> load_mtp(Backend& backend, DeviceArena& weights, const GgufCheckpoint& checkpoint,
                     const Config& config) {
  if (!has_mtp(checkpoint, config)) {
    return invalid("the checkpoint carries no MTP block (" + prefix(config) + "nextn.*)");
  }
  const std::string p = prefix(config);
  const std::int64_t width = static_cast<std::int64_t>(config.hc) * config.hidden;
  Mtp mtp;
  COOKILLM_ASSIGN_OR_RETURN(mtp.eh_proj, load_matrix(backend, weights, checkpoint,
                                                     p + "nextn.eh_proj.weight", config.hidden,
                                                     2 * static_cast<std::int64_t>(config.hidden)));
  COOKILLM_ASSIGN_OR_RETURN(
      mtp.enorm,
      load_f32(backend, weights, checkpoint, p + "nextn.enorm.weight", Dims({1, config.hidden})));
  COOKILLM_ASSIGN_OR_RETURN(mtp.hnorm, load_f32(backend, weights, checkpoint,
                                                p + "nextn.hnorm.weight", Dims({1, width})));
  COOKILLM_ASSIGN_OR_RETURN(mtp.attn_mixer,
                            load_mixer(backend, weights, checkpoint, p + "hc_attn", config, true));
  COOKILLM_ASSIGN_OR_RETURN(mtp.ffn_mixer,
                            load_mixer(backend, weights, checkpoint, p + "hc_ffn", config, true));
  COOKILLM_ASSIGN_OR_RETURN(mtp.attention,
                            load_attention(backend, weights, checkpoint, config.layers, config));
  COOKILLM_ASSIGN_OR_RETURN(mtp.moe, load_moe(backend, weights, checkpoint, config.layers, config));
  COOKILLM_ASSIGN_OR_RETURN(
      mtp.head_mixer, load_mixer(backend, weights, checkpoint, p + "nextn.hc_head", config, false));
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());
  return mtp;
}

std::size_t mtp_scratch_bytes(const Backend& backend, const Model& model, const Mtp& mtp,
                              std::int64_t n, std::int64_t capacity) {
  const Config& config = model.config;
  const std::size_t hidden = aligned_f32_bytes(Dims({n, config.hidden}));
  const std::size_t q8 = aligned_q8_bytes(n, config.hidden);
  // The normed embedding, the normed h and their pairs, held through the step; the projection of
  // the pairs quantizes them itself.
  const std::size_t pairs = hidden + aligned_f32_bytes(Dims({n, 1, config.hc * config.hidden})) +
                            aligned_f32_bytes(Dims({n, config.hc, 2 * config.hidden}));
  // Then the block as enqueue_step runs a layer, and the head over at most n output rows.
  const std::size_t block =
      std::max(q8 + std::max(mix_scratch_bytes(backend, mtp.attn_mixer, n, config),
                             attention_scratch_bytes(backend, mtp.attention, n, capacity, config)),
               q8 + std::max(mix_scratch_bytes(backend, mtp.ffn_mixer, n, config),
                             moe_scratch_bytes(backend, mtp.moe, n, config)));
  const std::size_t head = aligned_f32_bytes(Dims({n, config.hc * config.hidden})) +
                           normed_bytes(n, config) + hidden + (model.output.quantized() ? q8 : 0) +
                           std::max(mix_scratch_bytes(backend, mtp.head_mixer, n, config),
                                    linear_scratch_bytes(backend, model.output, n, true));
  const std::size_t held =
      2 * hidden + aligned_f32_bytes(Dims({n, config.hc})) + normed_bytes(n, config);
  return pairs + std::max(linear_scratch_bytes(backend, mtp.eh_proj, n * config.hc, false),
                          held + std::max(block, head));
}

Status mtp_step(Backend& backend, DeviceArena& scratch, const TensorView& logits,
                const TensorView& h_out, const TensorView& tokens, const TensorView& h_in,
                const TensorView& outputs, const Step& step, const Model& model, const Mtp& mtp,
                const AttentionCache& cache) {
  const Config& config = model.config;
  const std::int64_t n = step.n;
  const std::int64_t width = static_cast<std::int64_t>(config.hc) * config.hidden;
  const std::int64_t k = outputs.rank() == 1 ? outputs.shape()[0] : -1;
  if (n <= 0 || k < 0 || k > n || tokens.shape() != Dims({n}) || h_in.shape() != Dims({n, width}) ||
      h_out.shape() != Dims({n, width}) || logits.shape() != Dims({k, model.vocab()})) {
    return invalid("mtp_step takes I32 tokens [n], F32 h_in and h_out [n, " +
                   std::to_string(width) + "], I32 outputs [k <= n] and F32 logits [k, " +
                   std::to_string(model.vocab()) + "]");
  }
  const DeviceArena::Mark before = scratch.mark();
  const Status status = [&]() -> Status {
    // The pair each stream projects: the normed embedding, shared, and the stream of the normed h.
    TensorView e;
    COOKILLM_ASSIGN_OR_RETURN(e, allocate(backend, scratch, DType::kF32, Dims({n, config.hidden})));
    COOKILLM_RETURN_IF_ERROR(embed_bf16_f32(backend, e, tokens, model.embed));
    TensorView e3;
    COOKILLM_ASSIGN_OR_RETURN(e3, reshaped(e, Dims({n, 1, config.hidden}), backend));
    COOKILLM_RETURN_IF_ERROR(rms_norm_f32(backend, e3, e3, mtp.enorm, config.rms_eps));
    TensorView hn;
    COOKILLM_ASSIGN_OR_RETURN(hn, allocate(backend, scratch, DType::kF32, Dims({n, 1, width})));
    TensorView h3;
    COOKILLM_ASSIGN_OR_RETURN(h3, reshaped(h_in, Dims({n, 1, width}), backend));
    COOKILLM_RETURN_IF_ERROR(rms_norm_f32(backend, hn, h3, mtp.hnorm, config.rms_eps));
    TensorView hn_streams;
    COOKILLM_ASSIGN_OR_RETURN(hn_streams,
                              reshaped(hn, Dims({n, config.hc, config.hidden}), backend));
    TensorView paired;
    COOKILLM_ASSIGN_OR_RETURN(
        paired, allocate(backend, scratch, DType::kF32, Dims({n, config.hc, 2 * config.hidden})));
    COOKILLM_RETURN_IF_ERROR(hc_pair(backend, paired, e, hn_streams));
    TensorView paired_rows;
    COOKILLM_ASSIGN_OR_RETURN(
        paired_rows,
        reshaped(paired, Dims({n * config.hc, 2 * static_cast<std::int64_t>(config.hidden)}),
                 backend));
    // One product over all hc * n rows, as llama.cpp runs it; it writes the streams in h_out.
    TensorView streams_rows;
    COOKILLM_ASSIGN_OR_RETURN(streams_rows,
                              reshaped(h_out, Dims({n * config.hc, config.hidden}), backend));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, streams_rows, paired_rows, mtp.eh_proj));
    TensorView streams;
    COOKILLM_ASSIGN_OR_RETURN(streams,
                              reshaped(h_out, Dims({n, config.hc, config.hidden}), backend));

    // The block, as enqueue_step runs a trunk layer with full attention.
    const Dims hidden({n, config.hidden});
    TensorView x;
    COOKILLM_ASSIGN_OR_RETURN(x, allocate(backend, scratch, DType::kF32, hidden));
    TensorView block;
    COOKILLM_ASSIGN_OR_RETURN(block, allocate(backend, scratch, DType::kF32, hidden));
    TensorView inject;
    COOKILLM_ASSIGN_OR_RETURN(inject,
                              allocate(backend, scratch, DType::kF32, Dims({n, config.hc})));
    NormedStreams normed;
    COOKILLM_ASSIGN_OR_RETURN(normed, allocate_normed(backend, scratch, n, config));
    COOKILLM_RETURN_IF_ERROR(norm_streams(backend, normed, streams, mtp.attn_mixer, config));
    const DeviceArena::Mark layer_start = scratch.mark();
    TensorView q8;
    COOKILLM_ASSIGN_OR_RETURN(q8, allocate_q8(backend, scratch, n, config.hidden));
    COOKILLM_RETURN_IF_ERROR(mix(backend, scratch, x, q8, inject, normed, mtp.attn_mixer, config));
    COOKILLM_RETURN_IF_ERROR(
        attention_decode(backend, scratch, block, x, q8, mtp.attention, cache, step, config));
    COOKILLM_RETURN_IF_ERROR(
        combine_and_norm(backend, normed, streams, block, inject, mtp.ffn_mixer, config));
    COOKILLM_RETURN_IF_ERROR(scratch.release_to(layer_start));
    COOKILLM_ASSIGN_OR_RETURN(q8, allocate_q8(backend, scratch, n, config.hidden));
    COOKILLM_RETURN_IF_ERROR(mix(backend, scratch, x, q8, inject, normed, mtp.ffn_mixer, config));
    COOKILLM_RETURN_IF_ERROR(moe_decode(backend, scratch, block, x, q8, mtp.moe, step, config));
    COOKILLM_RETURN_IF_ERROR(hc_combine(backend, streams, block, inject));
    COOKILLM_RETURN_IF_ERROR(scratch.release_to(layer_start));
    if (k == 0) {
      return Status::ok();
    }

    // The head over the output rows, with the block's own head mixer and the trunk's output
    // matrix.
    TensorView picked;
    COOKILLM_ASSIGN_OR_RETURN(picked, allocate(backend, scratch, DType::kF32, Dims({k, width})));
    COOKILLM_RETURN_IF_ERROR(gather_rows_f32(backend, picked, h_out, outputs));
    TensorView picked_streams;
    COOKILLM_ASSIGN_OR_RETURN(picked_streams,
                              reshaped(picked, Dims({k, config.hc, config.hidden}), backend));
    NormedStreams head;
    COOKILLM_ASSIGN_OR_RETURN(head, allocate_normed(backend, scratch, k, config));
    COOKILLM_RETURN_IF_ERROR(norm_streams(backend, head, picked_streams, mtp.head_mixer, config));
    TensorView mixed;
    COOKILLM_ASSIGN_OR_RETURN(mixed,
                              allocate(backend, scratch, DType::kF32, Dims({k, config.hidden})));
    TensorView q8_head;
    if (model.output.quantized()) {
      COOKILLM_ASSIGN_OR_RETURN(q8_head, allocate_q8(backend, scratch, k, config.hidden));
    }
    COOKILLM_RETURN_IF_ERROR(
        mix(backend, scratch, mixed, q8_head, TensorView(), head, mtp.head_mixer, config));
    return linear(backend, scratch, logits, mixed, model.output, q8_head);
  }();
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

} // namespace cookillm::qwen4
