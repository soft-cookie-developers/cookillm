#include "support/model_run.hpp"

#include "core/half.hpp"
#include "kernels/embedding.hpp"
#include "kernels/int8_linear.hpp"
#include "kernels/norm.hpp"
#include "model/mlp.hpp"
#include "runtime/sequences.hpp"

#include <array>
#include <type_traits>
#include <variant>

namespace cookillm::testing {
namespace {

constexpr int kBlockSize = 16;

Result<TensorView> scratch_view(Backend& backend, DeviceArena& scratch, DType dtype, Dims shape) {
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(
      data, scratch.allocate(static_cast<std::size_t>(shape.product()) * dtype_size(dtype)));
  return TensorView::contiguous(data, dtype, shape, backend.device());
}

Result<TensorView> upload_i32(Backend& backend, DeviceArena& scratch,
                              const std::vector<std::int32_t>& values, Dims shape) {
  TensorView view;
  COOKILLM_ASSIGN_OR_RETURN(view, scratch_view(backend, scratch, DType::kI32, shape));
  COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(view.data(), values.data(), values.size() * 4));
  return view;
}

// One token of the stage-by-stage decode: the logits of `id` appended to sequence 0.
Status stage_step(Backend& backend, const Model& model, const ModelCache& cache,
                  SequenceTable& sequences, std::int32_t id, DeviceArena& scratch,
                  std::vector<float>& logits_out) {
  const std::array<int, 1> seqs = {0};
  StepTensors tensors;
  COOKILLM_ASSIGN_OR_RETURN(tensors, sequences.step(seqs));
  const std::vector<std::int32_t> ids = {id};
  const Dims row({1, model.hidden()});
  const float eps = static_cast<float>(model.config.rms_norm_eps);

  StepBatch batch;
  TensorView id_view;
  COOKILLM_ASSIGN_OR_RETURN(id_view, upload_i32(backend, scratch, ids, Dims({1})));
  COOKILLM_ASSIGN_OR_RETURN(batch.attention.positions,
                            upload_i32(backend, scratch, tensors.positions, Dims({1, 3})));
  COOKILLM_ASSIGN_OR_RETURN(batch.attention.slots,
                            upload_i32(backend, scratch, tensors.cache_slots, Dims({1})));
  COOKILLM_ASSIGN_OR_RETURN(
      batch.attention.block_tables,
      upload_i32(backend, scratch, tensors.block_tables, Dims({1, sequences.max_blocks()})));
  COOKILLM_ASSIGN_OR_RETURN(batch.attention.context_lens,
                            upload_i32(backend, scratch, tensors.context_lens, Dims({1})));
  COOKILLM_ASSIGN_OR_RETURN(batch.state_slots,
                            upload_i32(backend, scratch, tensors.state_slots, Dims({1})));

  TensorView hidden;
  COOKILLM_ASSIGN_OR_RETURN(hidden, scratch_view(backend, scratch, DType::kBF16, row));
  TensorView residual;
  COOKILLM_ASSIGN_OR_RETURN(residual, scratch_view(backend, scratch, DType::kBF16, row));
  TensorView normed;
  COOKILLM_ASSIGN_OR_RETURN(normed, scratch_view(backend, scratch, DType::kBF16, row));
  TensorView mixed;
  COOKILLM_ASSIGN_OR_RETURN(mixed, scratch_view(backend, scratch, DType::kBF16, row));
  COOKILLM_RETURN_IF_ERROR(backend.fill_zero(residual.data(), residual.nbytes()));
  COOKILLM_RETURN_IF_ERROR(embed_int8(backend, hidden, id_view, model.embed_table,
                                      model.embed_scales, model.embed_group_size));
  for (std::size_t i = 0; i < model.layers.size(); ++i) {
    const DecoderLayer& layer = model.layers[i];
    COOKILLM_RETURN_IF_ERROR(
        add_rms_norm(backend, normed, residual, hidden, layer.input_norm, eps));
    if (const auto* net = std::get_if<GatedDeltaNet>(&layer.mixer)) {
      COOKILLM_RETURN_IF_ERROR(gated_deltanet_decode(backend, mixed, normed, *net,
                                                     std::get<DeltaNetState>(cache.layers[i]),
                                                     batch.state_slots, scratch));
    } else {
      COOKILLM_RETURN_IF_ERROR(
          full_attention_decode(backend, mixed, normed, std::get<FullAttention>(layer.mixer),
                                std::get<KvCacheLayer>(cache.layers[i]), batch.attention, scratch));
    }
    COOKILLM_RETURN_IF_ERROR(add_rms_norm(backend, normed, residual, mixed, layer.post_norm, eps));
    COOKILLM_RETURN_IF_ERROR(mlp_forward(backend, hidden, normed, layer.mlp, scratch));
  }
  COOKILLM_RETURN_IF_ERROR(add_rms_norm(backend, normed, residual, hidden, model.norm, eps));
  TensorView logits;
  COOKILLM_ASSIGN_OR_RETURN(logits,
                            scratch_view(backend, scratch, DType::kBF16, Dims({1, model.vocab()})));
  COOKILLM_RETURN_IF_ERROR(int8_linear(backend, logits, normed, model.lm_head));
  std::vector<std::uint16_t> bits(static_cast<std::size_t>(model.vocab()));
  COOKILLM_RETURN_IF_ERROR(backend.copy_to_host(bits.data(), logits.data(), bits.size() * 2));
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());
  logits_out.resize(bits.size());
  for (std::size_t i = 0; i < bits.size(); ++i) {
    logits_out[i] = bf16_bits_to_float(bits[i]);
  }
  return Status::ok();
}

} // namespace

Result<std::vector<std::vector<float>>> decode_stage_by_stage(Backend& backend, const Model& model,
                                                              std::span<const std::int32_t> ids) {
  const auto blocks = static_cast<std::int64_t>((ids.size() + kBlockSize - 1) / kBlockSize);
  Result<DeviceArena> cache_arena =
      DeviceArena::create(backend.allocator(), model_cache_bytes(model, 1, blocks, kBlockSize));
  COOKILLM_RETURN_IF_ERROR(cache_arena.status());
  ModelCache cache;
  COOKILLM_ASSIGN_OR_RETURN(
      cache, create_model_cache(backend, cache_arena.value(), model, 1, blocks, kBlockSize));
  Result<DeviceArena> scratch =
      DeviceArena::create(backend.allocator(), model_scratch_bytes(model, 1) +
                                                   static_cast<std::size_t>(model.vocab()) * 2 +
                                                   (std::size_t{1} << 20));
  COOKILLM_RETURN_IF_ERROR(scratch.status());
  SequenceTable sequences(1, blocks, kBlockSize, blocks);
  COOKILLM_RETURN_IF_ERROR(sequences.add().status());

  std::vector<std::vector<float>> rows;
  for (const std::int32_t id : ids) {
    const DeviceArena::Mark before = scratch.value().mark();
    rows.emplace_back();
    const Status status =
        stage_step(backend, model, cache, sequences, id, scratch.value(), rows.back());
    COOKILLM_RETURN_IF_ERROR(backend.synchronize());
    COOKILLM_RETURN_IF_ERROR(scratch.value().release_to(before));
    COOKILLM_RETURN_IF_ERROR(status);
  }
  return rows;
}

Result<std::vector<std::vector<float>>> decode_with_generator(Backend& backend, const Model& model,
                                                              std::span<const std::int32_t> ids) {
  GeneratorLimits limits;
  limits.max_tokens = static_cast<int>(ids.size());
  limits.block_size = kBlockSize;
  Result<Generator> generator = Generator::create(backend, model, limits);
  COOKILLM_RETURN_IF_ERROR(generator.status());
  int seq = 0;
  COOKILLM_ASSIGN_OR_RETURN(seq, generator.value().add_sequence());
  const std::array<int, 1> seqs = {seq};
  std::vector<std::vector<float>> rows;
  for (const std::int32_t id : ids) {
    std::vector<float> logits;
    COOKILLM_ASSIGN_OR_RETURN(logits,
                              generator.value().step(seqs, std::span<const std::int32_t>(&id, 1)));
    rows.push_back(std::move(logits));
  }
  return rows;
}

} // namespace cookillm::testing
