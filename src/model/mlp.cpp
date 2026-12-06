#include "model/mlp.hpp"

#include "kernels/elementwise.hpp"
#include "model/weights.hpp"

#include <cstddef>
#include <cstdint>

namespace cookillm {
namespace {

constexpr int kGroupSize = 128;

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "mlp: " + what);
}

Result<Int4Linear> load_staged(Backend& backend, DeviceArena& weights, DeviceArena& staging,
                               const ShardedCheckpoint& checkpoint, const std::string& name) {
  TensorView packed;
  COOKILLM_ASSIGN_OR_RETURN(packed,
                            upload_tensor(backend, staging, checkpoint, name + ".weight_packed"));
  TensorView scales;
  COOKILLM_ASSIGN_OR_RETURN(scales,
                            upload_tensor(backend, staging, checkpoint, name + ".weight_scale"));
  Int4Linear linear;
  COOKILLM_ASSIGN_OR_RETURN(linear,
                            prepare_int4_linear(backend, weights, packed, scales, kGroupSize));
  // Staging may be reused, and the checkpoint unmapped, only once the copies have run.
  COOKILLM_RETURN_IF_ERROR(backend.synchronize());
  return linear;
}

} // namespace

Result<Int4Linear> load_int4_linear(Backend& backend, DeviceArena& weights, DeviceArena& staging,
                                    const ShardedCheckpoint& checkpoint, const std::string& name) {
  const DeviceArena::Mark start = staging.mark();
  Result<Int4Linear> linear = load_staged(backend, weights, staging, checkpoint, name);
  COOKILLM_RETURN_IF_ERROR(staging.release_to(start));
  return linear;
}

Result<Mlp> load_mlp(Backend& backend, DeviceArena& weights, DeviceArena& staging,
                     const ShardedCheckpoint& checkpoint, const std::string& prefix) {
  Mlp mlp;
  COOKILLM_ASSIGN_OR_RETURN(
      mlp.gate, load_int4_linear(backend, weights, staging, checkpoint, prefix + ".gate_proj"));
  COOKILLM_ASSIGN_OR_RETURN(
      mlp.up, load_int4_linear(backend, weights, staging, checkpoint, prefix + ".up_proj"));
  COOKILLM_ASSIGN_OR_RETURN(
      mlp.down, load_int4_linear(backend, weights, staging, checkpoint, prefix + ".down_proj"));
  if (mlp.gate.in_features != mlp.up.in_features || mlp.gate.out_features != mlp.up.out_features ||
      mlp.down.in_features != mlp.gate.out_features ||
      mlp.down.out_features != mlp.gate.in_features) {
    return invalid("projection shapes under " + prefix + " do not chain");
  }
  return mlp;
}

Status mlp_forward(Backend& backend, const TensorView& out, const TensorView& in, const Mlp& mlp,
                   DeviceArena& scratch) {
  if (in.rank() != 2) {
    return invalid("in has shape " + in.shape().to_string() + ", expected rank 2");
  }
  const std::int64_t rows = in.shape()[0];
  const std::int64_t intermediate = mlp.gate.out_features;
  const std::size_t bytes = static_cast<std::size_t>(rows * intermediate) * 2;

  const DeviceArena::Mark before = scratch.mark();
  auto run = [&]() -> Status {
    void* gate = nullptr;
    COOKILLM_ASSIGN_OR_RETURN(gate, scratch.allocate(bytes));
    void* up = nullptr;
    COOKILLM_ASSIGN_OR_RETURN(up, scratch.allocate(bytes));
    TensorView gate_view;
    COOKILLM_ASSIGN_OR_RETURN(
        gate_view,
        TensorView::contiguous(gate, DType::kBF16, Dims({rows, intermediate}), backend.device()));
    TensorView up_view;
    COOKILLM_ASSIGN_OR_RETURN(
        up_view,
        TensorView::contiguous(up, DType::kBF16, Dims({rows, intermediate}), backend.device()));
    COOKILLM_RETURN_IF_ERROR(int4_linear(backend, gate_view, in, mlp.gate, scratch));
    COOKILLM_RETURN_IF_ERROR(int4_linear(backend, up_view, in, mlp.up, scratch));
    // The activation overwrites the gate output in place.
    COOKILLM_RETURN_IF_ERROR(silu_mul(backend, gate_view, gate_view, up_view));
    return int4_linear(backend, out, gate_view, mlp.down, scratch);
  };
  const Status status = run();
  // Work on the backend runs in order, so the intermediates are not reused before it is done.
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

} // namespace cookillm
