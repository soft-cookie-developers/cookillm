#include "support/attention_run.hpp"

#include "core/half.hpp"

#include <cstdint>

namespace cookillm::testing {
namespace {

template <typename T>
Result<TensorView> to_device(Backend& backend, DeviceArena& arena, const std::vector<T>& values,
                             DType dtype, Dims shape) {
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(data, arena.allocate(values.size() * sizeof(T)));
  COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(data, values.data(), values.size() * sizeof(T)));
  return TensorView::contiguous(data, dtype, shape, backend.device());
}

} // namespace

Result<std::vector<std::vector<float>>>
run_attention_decode(Backend& backend, const FullAttention& attention, const KvCacheLayer& cache,
                     const DecodePlan& plan,
                     const std::vector<std::vector<DecodePlan::Entry>>& steps, const NpyF32& x,
                     int seqs, DeviceArena& scratch) {
  const std::int64_t hidden = x.shape[1];
  std::vector<std::vector<float>> outputs(static_cast<std::size_t>(seqs));
  for (const auto& entries : steps) {
    const auto batch = static_cast<std::int64_t>(entries.size());
    const DecodeStepTensors step = plan.step(entries);
    std::vector<std::uint16_t> in;
    for (const DecodePlan::Entry& entry : entries) {
      for (std::int64_t i = 0; i < hidden; ++i) {
        in.push_back(
            float_to_bf16_bits(x.values[static_cast<std::size_t>(entry.token * hidden + i)]));
      }
    }

    const DeviceArena::Mark before = scratch.mark();
    DecodeBatch tensors;
    COOKILLM_ASSIGN_OR_RETURN(tensors.positions, to_device(backend, scratch, step.positions,
                                                           DType::kI32, Dims({batch, 3})));
    COOKILLM_ASSIGN_OR_RETURN(tensors.slots,
                              to_device(backend, scratch, step.slots, DType::kI32, Dims({batch})));
    COOKILLM_ASSIGN_OR_RETURN(tensors.block_tables,
                              to_device(backend, scratch, step.block_tables, DType::kI32,
                                        Dims({batch, plan.max_blocks()})));
    COOKILLM_ASSIGN_OR_RETURN(tensors.context_lens, to_device(backend, scratch, step.context_lens,
                                                              DType::kI32, Dims({batch})));
    TensorView in_view;
    COOKILLM_ASSIGN_OR_RETURN(in_view,
                              to_device(backend, scratch, in, DType::kBF16, Dims({batch, hidden})));
    const std::vector<std::uint16_t> zeros(in.size(), 0);
    TensorView out_view;
    COOKILLM_ASSIGN_OR_RETURN(
        out_view, to_device(backend, scratch, zeros, DType::kBF16, Dims({batch, hidden})));

    COOKILLM_RETURN_IF_ERROR(
        full_attention_decode(backend, out_view, in_view, attention, cache, tensors, scratch));
    std::vector<std::uint16_t> out(in.size());
    COOKILLM_RETURN_IF_ERROR(backend.copy_to_host(out.data(), out_view.data(), out.size() * 2));
    COOKILLM_RETURN_IF_ERROR(backend.synchronize());
    COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));

    for (std::size_t e = 0; e < entries.size(); ++e) {
      std::vector<float>& rows = outputs[static_cast<std::size_t>(entries[e].seq)];
      if (static_cast<std::int64_t>(rows.size()) != entries[e].token * hidden) {
        return Status(StatusCode::kInvalidArgument,
                      "steps must give each sequence's tokens in order");
      }
      for (std::int64_t i = 0; i < hidden; ++i) {
        rows.push_back(bf16_bits_to_float(
            out[e * static_cast<std::size_t>(hidden) + static_cast<std::size_t>(i)]));
      }
    }
  }
  return outputs;
}

} // namespace cookillm::testing
