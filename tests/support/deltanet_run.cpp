#include "support/deltanet_run.hpp"

#include "core/half.hpp"
#include "support/refs.hpp"

#include <cstdint>
#include <functional>

namespace cookillm::testing {
namespace {

using Entries = std::vector<DecodePlan::Entry>;

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "deltanet run: " + what);
}

template <typename T>
Result<TensorView> upload(Backend& backend, DeviceArena& arena, const std::vector<T>& values,
                          DType dtype, Dims shape) {
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(data, arena.allocate(values.size() * sizeof(T)));
  COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(data, values.data(), values.size() * sizeof(T)));
  return TensorView::contiguous(data, dtype, shape, backend.device());
}

// Rows `rows` of `ref` as BF16 of shape `shape`.
Result<TensorView> upload_rows(Backend& backend, DeviceArena& arena, const NpyF32& ref,
                               const std::vector<int>& rows, Dims shape) {
  const std::size_t width = ref.values.size() / static_cast<std::size_t>(ref.shape[0]);
  std::vector<std::uint16_t> bits;
  bits.reserve(rows.size() * width);
  for (const int row : rows) {
    for (std::size_t i = 0; i < width; ++i) {
      bits.push_back(float_to_bf16_bits(ref.values[static_cast<std::size_t>(row) * width + i]));
    }
  }
  if (static_cast<std::int64_t>(bits.size()) != shape.product()) {
    return invalid("reference rows do not fill " + shape.to_string());
  }
  return upload(backend, arena, bits, DType::kBF16, shape);
}

std::vector<int> tokens_of(const Entries& entries) {
  std::vector<int> tokens;
  for (const DecodePlan::Entry& entry : entries) {
    tokens.push_back(entry.token);
  }
  return tokens;
}

Result<TensorView> bf16_scratch(Backend& backend, DeviceArena& arena, Dims shape) {
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(data, arena.allocate(static_cast<std::size_t>(shape.product()) * 2));
  return TensorView::contiguous(data, DType::kBF16, shape, backend.device());
}

Result<std::vector<float>> download(Backend& backend, const TensorView& view) {
  std::vector<std::uint16_t> bits(static_cast<std::size_t>(view.numel()));
  COOKILLM_RETURN_IF_ERROR(backend.copy_to_host(bits.data(), view.data(), bits.size() * 2));
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());
  return to_float(bits);
}

// Appends each entry's row of `values` to its sequence, checking that the sequence is at the
// entry's token.
Status append_rows(std::vector<DeltaNetRows>& rows, std::vector<float> DeltaNetRows::* stage,
                   const Entries& entries, const std::vector<float>& values) {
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

Status download_into(Backend& backend, std::vector<DeltaNetRows>& rows,
                     std::vector<float> DeltaNetRows::* stage, const Entries& entries,
                     const TensorView& view) {
  std::vector<float> values;
  COOKILLM_ASSIGN_OR_RETURN(values, download(backend, view));
  return append_rows(rows, stage, entries, values);
}

// A fresh state for `seqs` sequences, `body` once per step with the step's slots in `scratch`
// (given back after), then each sequence's final recurrent state. The state's memory goes back
// to `state_arena` at the end.
Status for_each_step(
    Backend& backend, const GatedDeltaNet& layer, const DecodeSteps& steps, int seqs,
    DeviceArena& state_arena, DeviceArena& scratch, std::vector<DeltaNetRows>& rows,
    const std::function<Status(const DeltaNetState&, const Entries&, const TensorView&)>& body) {
  const DeviceArena::Mark fresh = state_arena.mark();
  DeltaNetState state;
  COOKILLM_ASSIGN_OR_RETURN(state, create_deltanet_state(backend, state_arena, layer, seqs));
  for (const Entries& entries : steps) {
    std::vector<std::int32_t> slot_values;
    for (const DecodePlan::Entry& entry : entries) {
      slot_values.push_back(entry.seq);
    }
    const DeviceArena::Mark before = scratch.mark();
    TensorView slots;
    COOKILLM_ASSIGN_OR_RETURN(slots, upload(backend, scratch, slot_values, DType::kI32,
                                            Dims({static_cast<std::int64_t>(entries.size())})));
    const Status status = body(state, entries, slots);
    COOKILLM_RETURN_IF_ERROR(backend.synchronize());
    COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
    COOKILLM_RETURN_IF_ERROR(status);
  }
  const std::int64_t per_slot = state.recurrent.numel() / seqs;
  for (int s = 0; s < seqs; ++s) {
    std::vector<float>& to = rows[static_cast<std::size_t>(s)].state;
    to.resize(static_cast<std::size_t>(per_slot));
    COOKILLM_RETURN_IF_ERROR(backend.copy_to_host(
        to.data(), static_cast<const float*>(state.recurrent.data()) + s * per_slot,
        to.size() * sizeof(float)));
  }
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());
  return state_arena.release_to(fresh);
}

} // namespace

Result<DeltaNetRefs> load_deltanet_refs(const std::string& layer) {
  DeltaNetRefs refs;
  for (const auto& [to, name] :
       {std::pair{&refs.x, "x"}, std::pair{&refs.qkv, "qkv"}, std::pair{&refs.z, "z"},
        std::pair{&refs.a, "a"}, std::pair{&refs.b, "b"}, std::pair{&refs.conv, "conv"},
        std::pair{&refs.core, "core"}, std::pair{&refs.normed, "normed"},
        std::pair{&refs.out, "out"}, std::pair{&refs.state, "state"}}) {
    COOKILLM_ASSIGN_OR_RETURN(*to, load_ref("gated_deltanet/" + layer + "." + name + ".npy"));
  }
  return refs;
}

Result<std::vector<DeltaNetRows>> run_deltanet_decode(Backend& backend, const GatedDeltaNet& layer,
                                                      const DecodeSteps& steps,
                                                      const DeltaNetRefs& refs, int seqs,
                                                      DeviceArena& state_arena,
                                                      DeviceArena& scratch) {
  std::vector<DeltaNetRows> rows(static_cast<std::size_t>(seqs));
  const std::int64_t hidden = refs.x.shape[1];
  const Status status = for_each_step(
      backend, layer, steps, seqs, state_arena, scratch, rows,
      [&](const DeltaNetState& state, const Entries& entries, const TensorView& slots) -> Status {
        const auto n = static_cast<std::int64_t>(entries.size());
        TensorView in;
        COOKILLM_ASSIGN_OR_RETURN(
            in, upload_rows(backend, scratch, refs.x, tokens_of(entries), Dims({n, hidden})));
        TensorView out;
        COOKILLM_ASSIGN_OR_RETURN(out, bf16_scratch(backend, scratch, Dims({n, hidden})));
        COOKILLM_RETURN_IF_ERROR(
            gated_deltanet_decode(backend, out, in, layer, state, slots, scratch));
        return download_into(backend, rows, &DeltaNetRows::out, entries, out);
      });
  COOKILLM_RETURN_IF_ERROR(status);
  return rows;
}

Result<std::vector<DeltaNetRows>> run_deltanet_chain(Backend& backend, const GatedDeltaNet& layer,
                                                     const DecodeSteps& steps,
                                                     const DeltaNetRefs& refs, int seqs,
                                                     DeviceArena& state_arena,
                                                     DeviceArena& scratch) {
  std::vector<DeltaNetRows> rows(static_cast<std::size_t>(seqs));
  const std::int64_t hidden = refs.x.shape[1];
  const Status status = for_each_step(
      backend, layer, steps, seqs, state_arena, scratch, rows,
      [&](const DeltaNetState& state, const Entries& entries, const TensorView& slots) -> Status {
        const auto n = static_cast<std::int64_t>(entries.size());
        const Dims heads({n, layer.value_heads, layer.value_dim});
        TensorView in;
        COOKILLM_ASSIGN_OR_RETURN(
            in, upload_rows(backend, scratch, refs.x, tokens_of(entries), Dims({n, hidden})));
        DeltaNetProjections p;
        COOKILLM_ASSIGN_OR_RETURN(p, deltanet_project(backend, in, layer, scratch));
        TensorView conv;
        COOKILLM_ASSIGN_OR_RETURN(conv,
                                  bf16_scratch(backend, scratch, Dims({n, layer.conv_channels()})));
        TensorView core;
        COOKILLM_ASSIGN_OR_RETURN(core, bf16_scratch(backend, scratch, heads));
        TensorView normed;
        COOKILLM_ASSIGN_OR_RETURN(normed, bf16_scratch(backend, scratch, heads));
        TensorView out;
        COOKILLM_ASSIGN_OR_RETURN(out, bf16_scratch(backend, scratch, Dims({n, hidden})));
        COOKILLM_RETURN_IF_ERROR(deltanet_convolve(backend, conv, p.qkv, layer, state, slots));
        COOKILLM_RETURN_IF_ERROR(
            deltanet_recur(backend, core, conv, p.a, p.b, layer, state, slots));
        COOKILLM_RETURN_IF_ERROR(deltanet_norm(backend, normed, core, p.z, layer));
        COOKILLM_RETURN_IF_ERROR(deltanet_output(backend, out, normed, layer, scratch));
        for (const auto& [view, stage] :
             {std::pair{&p.qkv, &DeltaNetRows::qkv}, std::pair{&p.z, &DeltaNetRows::z},
              std::pair{&p.a, &DeltaNetRows::a}, std::pair{&p.b, &DeltaNetRows::b},
              std::pair{&conv, &DeltaNetRows::conv}, std::pair{&core, &DeltaNetRows::core},
              std::pair{&normed, &DeltaNetRows::normed}, std::pair{&out, &DeltaNetRows::out}}) {
          COOKILLM_RETURN_IF_ERROR(download_into(backend, rows, stage, entries, *view));
        }
        return Status::ok();
      });
  COOKILLM_RETURN_IF_ERROR(status);
  return rows;
}

Result<std::vector<DeltaNetRows>>
run_deltanet_stateful_on_refs(Backend& backend, const GatedDeltaNet& layer,
                              const DecodeSteps& steps, const DeltaNetRefs& refs, int seqs,
                              DeviceArena& state_arena, DeviceArena& scratch) {
  std::vector<DeltaNetRows> rows(static_cast<std::size_t>(seqs));
  const Status status = for_each_step(
      backend, layer, steps, seqs, state_arena, scratch, rows,
      [&](const DeltaNetState& state, const Entries& entries, const TensorView& slots) -> Status {
        const auto n = static_cast<std::int64_t>(entries.size());
        const std::vector<int> tokens = tokens_of(entries);
        const Dims heads({n, layer.value_heads, layer.value_dim});
        const Dims channels({n, layer.conv_channels()});
        TensorView qkv;
        COOKILLM_ASSIGN_OR_RETURN(qkv, upload_rows(backend, scratch, refs.qkv, tokens, channels));
        TensorView conv_ref;
        COOKILLM_ASSIGN_OR_RETURN(conv_ref,
                                  upload_rows(backend, scratch, refs.conv, tokens, channels));
        const Dims gates({n, layer.value_heads});
        TensorView a;
        COOKILLM_ASSIGN_OR_RETURN(a, upload_rows(backend, scratch, refs.a, tokens, gates));
        TensorView b;
        COOKILLM_ASSIGN_OR_RETURN(b, upload_rows(backend, scratch, refs.b, tokens, gates));
        TensorView core_ref;
        COOKILLM_ASSIGN_OR_RETURN(core_ref,
                                  upload_rows(backend, scratch, refs.core, tokens, heads));
        TensorView z;
        COOKILLM_ASSIGN_OR_RETURN(
            z, upload_rows(backend, scratch, refs.z, tokens, Dims({n, layer.value_width()})));
        TensorView conv;
        COOKILLM_ASSIGN_OR_RETURN(conv, bf16_scratch(backend, scratch, channels));
        TensorView core;
        COOKILLM_ASSIGN_OR_RETURN(core, bf16_scratch(backend, scratch, heads));
        TensorView normed;
        COOKILLM_ASSIGN_OR_RETURN(normed, bf16_scratch(backend, scratch, heads));
        COOKILLM_RETURN_IF_ERROR(deltanet_convolve(backend, conv, qkv, layer, state, slots));
        COOKILLM_RETURN_IF_ERROR(
            deltanet_recur(backend, core, conv_ref, a, b, layer, state, slots));
        COOKILLM_RETURN_IF_ERROR(deltanet_norm(backend, normed, core_ref, z, layer));
        for (const auto& [view, stage] :
             {std::pair{&conv, &DeltaNetRows::conv}, std::pair{&core, &DeltaNetRows::core},
              std::pair{&normed, &DeltaNetRows::normed}}) {
          COOKILLM_RETURN_IF_ERROR(download_into(backend, rows, stage, entries, *view));
        }
        return Status::ok();
      });
  COOKILLM_RETURN_IF_ERROR(status);
  return rows;
}

Result<DeltaNetRows> run_deltanet_stateless_on_refs(Backend& backend, const GatedDeltaNet& layer,
                                                    const DeltaNetRefs& refs, int tokens,
                                                    DeviceArena& scratch) {
  std::vector<int> rows_wanted;
  for (int t = 0; t < tokens; ++t) {
    rows_wanted.push_back(t);
  }
  const auto n = static_cast<std::int64_t>(tokens);
  const std::int64_t hidden = refs.x.shape[1];
  const DeviceArena::Mark before = scratch.mark();
  DeltaNetRows rows;
  const Status status = [&]() -> Status {
    TensorView in;
    COOKILLM_ASSIGN_OR_RETURN(
        in, upload_rows(backend, scratch, refs.x, rows_wanted, Dims({n, hidden})));
    DeltaNetProjections p;
    COOKILLM_ASSIGN_OR_RETURN(p, deltanet_project(backend, in, layer, scratch));
    TensorView normed;
    COOKILLM_ASSIGN_OR_RETURN(normed, upload_rows(backend, scratch, refs.normed, rows_wanted,
                                                  Dims({n, layer.value_heads, layer.value_dim})));
    TensorView out;
    COOKILLM_ASSIGN_OR_RETURN(out, bf16_scratch(backend, scratch, Dims({n, hidden})));
    COOKILLM_RETURN_IF_ERROR(deltanet_output(backend, out, normed, layer, scratch));
    for (const auto& [view, stage] :
         {std::pair{&p.qkv, &rows.qkv}, std::pair{&p.z, &rows.z}, std::pair{&p.a, &rows.a},
          std::pair{&p.b, &rows.b}, std::pair{&out, &rows.out}}) {
      COOKILLM_ASSIGN_OR_RETURN(*stage, download(backend, *view));
    }
    return Status::ok();
  }();
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  COOKILLM_RETURN_IF_ERROR(status);
  return rows;
}

} // namespace cookillm::testing
