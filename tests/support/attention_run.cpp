#include "support/attention_run.hpp"

#include "core/half.hpp"
#include "support/refs.hpp"

#include <cstdint>
#include <functional>

namespace cookillm::testing {
namespace {

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "attention run: " + what);
}

Result<TensorView> upload(Backend& backend, DeviceArena& arena, const void* values,
                          std::size_t bytes, DType dtype, Dims shape) {
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(data, arena.allocate(bytes));
  COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(data, values, bytes));
  return TensorView::contiguous(data, dtype, shape, backend.device());
}

template <typename T>
Result<TensorView> upload(Backend& backend, DeviceArena& arena, const std::vector<T>& values,
                          DType dtype, Dims shape) {
  return upload(backend, arena, values.data(), values.size() * sizeof(T), dtype, shape);
}

// The rows of `ref` that the step's entries take, as BF16 of shape `shape`.
Result<TensorView> upload_rows(Backend& backend, DeviceArena& arena, const NpyF32& ref,
                               const std::vector<DecodePlan::Entry>& entries, Dims shape) {
  const std::size_t width = ref.values.size() / static_cast<std::size_t>(ref.shape[0]);
  std::vector<std::uint16_t> bits;
  for (const DecodePlan::Entry& entry : entries) {
    const auto row = ref.values.begin() + static_cast<std::ptrdiff_t>(entry.token * width);
    for (std::size_t i = 0; i < width; ++i) {
      bits.push_back(float_to_bf16_bits(row[static_cast<std::ptrdiff_t>(i)]));
    }
  }
  if (static_cast<std::int64_t>(bits.size()) != shape.product()) {
    return invalid("reference rows do not fill " + shape.to_string());
  }
  return upload(backend, arena, bits, DType::kBF16, shape);
}

Result<TensorView> zeros_bf16(Backend& backend, DeviceArena& arena, Dims shape) {
  const std::vector<std::uint16_t> zeros(static_cast<std::size_t>(shape.product()), 0);
  return upload(backend, arena, zeros, DType::kBF16, shape);
}

// The BF16 values of `view` (contiguous, or rows of a rank 2 view spaced apart) as float32, one
// row per batch entry: [entries, numel / entries].
Result<std::vector<float>> download(Backend& backend, const TensorView& view) {
  std::vector<std::uint16_t> bits(static_cast<std::size_t>(view.numel()));
  if (view.is_contiguous()) {
    COOKILLM_RETURN_IF_ERROR(backend.copy_to_host(bits.data(), view.data(), bits.size() * 2));
  } else {
    if (view.rank() != 2 || view.strides()[1] != 1) {
      return invalid("only contiguous views or spaced rows can be read back");
    }
    const std::int64_t rows = view.shape()[0];
    const std::int64_t cols = view.shape()[1];
    for (std::int64_t r = 0; r < rows; ++r) {
      COOKILLM_RETURN_IF_ERROR(backend.copy_to_host(bits.data() + r * cols,
                                                    static_cast<const std::uint16_t*>(view.data()) +
                                                        r * view.strides()[0],
                                                    static_cast<std::size_t>(cols) * 2));
    }
  }
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());
  return to_float(bits);
}

// Appends each entry's row of `values` to that entry's sequence in `rows`, checking that the
// sequence is at the entry's token.
Status append_rows(std::vector<AttentionRows>& rows, std::vector<float> AttentionRows::* stage,
                   const std::vector<DecodePlan::Entry>& entries,
                   const std::vector<float>& values) {
  const std::size_t width = values.size() / entries.size();
  for (std::size_t e = 0; e < entries.size(); ++e) {
    std::vector<float>& to = rows[static_cast<std::size_t>(entries[e].seq)].*stage;
    if (to.size() != static_cast<std::size_t>(entries[e].token) * width) {
      return invalid("steps must give each sequence's tokens in order");
    }
    to.insert(to.end(), values.begin() + static_cast<std::ptrdiff_t>(e * width),
              values.begin() + static_cast<std::ptrdiff_t>((e + 1) * width));
  }
  return Status::ok();
}

using StepBody = std::function<Status(const std::vector<DecodePlan::Entry>&, const DecodeBatch&)>;

// Runs `body` once per step with that step's batch tensors in `scratch`, giving them back after.
Status for_each_step(Backend& backend, const DecodePlan& plan, const DecodeSteps& steps,
                     DeviceArena& scratch, const StepBody& body) {
  for (const auto& entries : steps) {
    const auto batch = static_cast<std::int64_t>(entries.size());
    const DecodeStepTensors step = plan.step(entries);
    const DeviceArena::Mark before = scratch.mark();
    DecodeBatch tensors;
    COOKILLM_ASSIGN_OR_RETURN(
        tensors.positions, upload(backend, scratch, step.positions, DType::kI32, Dims({batch, 3})));
    COOKILLM_ASSIGN_OR_RETURN(tensors.slots,
                              upload(backend, scratch, step.slots, DType::kI32, Dims({batch})));
    COOKILLM_ASSIGN_OR_RETURN(
        tensors.block_tables,
        upload(backend, scratch, step.block_tables, DType::kI32, Dims({batch, plan.max_blocks()})));
    COOKILLM_ASSIGN_OR_RETURN(tensors.context_lens, upload(backend, scratch, step.context_lens,
                                                           DType::kI32, Dims({batch})));
    const Status status = body(entries, tensors);
    COOKILLM_RETURN_IF_ERROR(backend.synchronize());
    COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
    COOKILLM_RETURN_IF_ERROR(status);
  }
  return Status::ok();
}

Dims heads_shape(std::int64_t batch, std::int64_t heads, std::int64_t head_dim) {
  return Dims({batch, heads, head_dim});
}

} // namespace

Result<AttentionRefs> load_attention_refs(const std::string& layer) {
  AttentionRefs refs;
  for (const auto& [to, name] :
       {std::pair{&refs.x, "x"}, std::pair{&refs.q_raw, "q_raw"}, std::pair{&refs.k_raw, "k_raw"},
        std::pair{&refs.q, "q"}, std::pair{&refs.gate, "gate"}, std::pair{&refs.k, "k"},
        std::pair{&refs.v, "v"}, std::pair{&refs.attn, "attn"}, std::pair{&refs.gated, "gated"},
        std::pair{&refs.out, "out"}}) {
    COOKILLM_ASSIGN_OR_RETURN(*to, load_ref("full_attention/" + layer + "." + name + ".npy"));
  }
  return refs;
}

Result<std::vector<AttentionRows>>
run_attention_decode(Backend& backend, const FullAttention& a, const KvCacheLayer& cache,
                     const DecodePlan& plan, const DecodeSteps& steps, const AttentionRefs& refs,
                     int seqs, DeviceArena& scratch) {
  std::vector<AttentionRows> rows(static_cast<std::size_t>(seqs));
  const std::int64_t hidden = refs.x.shape[1];
  const Status status = for_each_step(
      backend, plan, steps, scratch, [&](const auto& entries, const DecodeBatch& batch) -> Status {
        const auto n = static_cast<std::int64_t>(entries.size());
        TensorView in;
        COOKILLM_ASSIGN_OR_RETURN(
            in, upload_rows(backend, scratch, refs.x, entries, Dims({n, hidden})));
        TensorView out;
        COOKILLM_ASSIGN_OR_RETURN(out, zeros_bf16(backend, scratch, Dims({n, hidden})));
        COOKILLM_RETURN_IF_ERROR(full_attention_decode(backend, out, in, a, cache, batch, scratch));
        std::vector<float> values;
        COOKILLM_ASSIGN_OR_RETURN(values, download(backend, out));
        return append_rows(rows, &AttentionRows::out, entries, values);
      });
  COOKILLM_RETURN_IF_ERROR(status);
  return rows;
}

Result<std::vector<AttentionRows>>
run_attention_chain(Backend& backend, const FullAttention& a, const KvCacheLayer& cache,
                    const DecodePlan& plan, const DecodeSteps& steps, const AttentionRefs& refs,
                    int seqs, DeviceArena& scratch) {
  std::vector<AttentionRows> rows(static_cast<std::size_t>(seqs));
  const std::int64_t hidden = refs.x.shape[1];
  const Status status = for_each_step(
      backend, plan, steps, scratch, [&](const auto& entries, const DecodeBatch& batch) -> Status {
        const auto n = static_cast<std::int64_t>(entries.size());
        TensorView in;
        COOKILLM_ASSIGN_OR_RETURN(
            in, upload_rows(backend, scratch, refs.x, entries, Dims({n, hidden})));
        AttentionProjections p;
        COOKILLM_ASSIGN_OR_RETURN(p,
                                  full_attention_project(backend, in, a, batch.positions, scratch));
        TensorView gated;
        COOKILLM_ASSIGN_OR_RETURN(
            gated, zeros_bf16(backend, scratch, heads_shape(n, a.heads, a.head_dim)));
        COOKILLM_RETURN_IF_ERROR(full_attention_attend(backend, gated, p, a, cache, batch));
        TensorView out;
        COOKILLM_ASSIGN_OR_RETURN(out, zeros_bf16(backend, scratch, Dims({n, hidden})));
        COOKILLM_RETURN_IF_ERROR(full_attention_output(backend, out, gated, a, scratch));
        for (const auto& [view, stage] :
             {std::pair{&p.q, &AttentionRows::q}, std::pair{&p.gate, &AttentionRows::gate},
              std::pair{&p.k, &AttentionRows::k}, std::pair{&p.v, &AttentionRows::v},
              std::pair{&gated, &AttentionRows::gated}, std::pair{&out, &AttentionRows::out}}) {
          std::vector<float> values;
          COOKILLM_ASSIGN_OR_RETURN(values, download(backend, *view));
          COOKILLM_RETURN_IF_ERROR(append_rows(rows, stage, entries, values));
        }
        return Status::ok();
      });
  COOKILLM_RETURN_IF_ERROR(status);
  return rows;
}

Result<std::vector<AttentionRows>>
run_attention_stages_on_refs(Backend& backend, const FullAttention& a, const KvCacheLayer& cache,
                             const DecodePlan& plan, const DecodeSteps& steps,
                             const AttentionRefs& refs, int seqs, DeviceArena& scratch) {
  std::vector<AttentionRows> rows(static_cast<std::size_t>(seqs));
  const std::int64_t hidden = refs.x.shape[1];
  const Status status = for_each_step(
      backend, plan, steps, scratch, [&](const auto& entries, const DecodeBatch& batch) -> Status {
        const auto n = static_cast<std::int64_t>(entries.size());
        AttentionProjections p;
        COOKILLM_ASSIGN_OR_RETURN(p.q, upload_rows(backend, scratch, refs.q, entries,
                                                   heads_shape(n, a.heads, a.head_dim)));
        COOKILLM_ASSIGN_OR_RETURN(p.gate, upload_rows(backend, scratch, refs.gate, entries,
                                                      Dims({n * a.heads, a.head_dim})));
        COOKILLM_ASSIGN_OR_RETURN(p.k, upload_rows(backend, scratch, refs.k, entries,
                                                   heads_shape(n, a.kv_heads, a.head_dim)));
        COOKILLM_ASSIGN_OR_RETURN(p.v, upload_rows(backend, scratch, refs.v, entries,
                                                   heads_shape(n, a.kv_heads, a.head_dim)));
        TensorView gated;
        COOKILLM_ASSIGN_OR_RETURN(
            gated, zeros_bf16(backend, scratch, heads_shape(n, a.heads, a.head_dim)));
        COOKILLM_RETURN_IF_ERROR(full_attention_attend(backend, gated, p, a, cache, batch));
        TensorView gated_ref;
        COOKILLM_ASSIGN_OR_RETURN(gated_ref, upload_rows(backend, scratch, refs.gated, entries,
                                                         heads_shape(n, a.heads, a.head_dim)));
        TensorView out;
        COOKILLM_ASSIGN_OR_RETURN(out, zeros_bf16(backend, scratch, Dims({n, hidden})));
        COOKILLM_RETURN_IF_ERROR(full_attention_output(backend, out, gated_ref, a, scratch));
        for (const auto& [view, stage] :
             {std::pair{&gated, &AttentionRows::gated}, std::pair{&out, &AttentionRows::out}}) {
          std::vector<float> values;
          COOKILLM_ASSIGN_OR_RETURN(values, download(backend, *view));
          COOKILLM_RETURN_IF_ERROR(append_rows(rows, stage, entries, values));
        }
        return Status::ok();
      });
  COOKILLM_RETURN_IF_ERROR(status);
  return rows;
}

} // namespace cookillm::testing
