#include "kernels/linear.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/int4_linear.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/int4_linear.hpp"
#endif

#include <cstddef>
#include <string>

namespace cookillm {

using kernel_checks::check_matrix;
using kernel_checks::check_shape;
using kernel_checks::invalid;

namespace {

// A contiguous copy of `view` in memory from `arena`, on the backend's device.
Result<TensorView> copy_into(Backend& backend, DeviceArena& arena, const TensorView& view) {
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(data, arena.allocate(static_cast<std::size_t>(view.nbytes())));
  COOKILLM_RETURN_IF_ERROR(
      backend.copy_to_device(data, view.data(), static_cast<std::size_t>(view.nbytes())));
  return TensorView::contiguous(data, view.dtype(), view.shape(), backend.device());
}

Status unsupported(const char* kernel, const Backend& backend) {
  return invalid(kernel, "no implementation for " + std::string(device_name(backend.device())) +
                             " in this build");
}

} // namespace

Result<Int4Linear> prepare_int4_linear(Backend& backend, DeviceArena& arena,
                                       const TensorView& packed, const TensorView& scales,
                                       int group_size) {
  constexpr const char* kName = "prepare_int4_linear";
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, packed, kName, "packed", DType::kI32));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, scales, kName, "scales", DType::kF16));
  if (arena.device() != backend.device()) {
    return invalid(kName, "arena memory is on " + std::string(device_name(arena.device())) +
                              " but the backend runs on " +
                              std::string(device_name(backend.device())));
  }
  if (group_size <= 0 || group_size % 8 != 0) {
    return invalid(kName,
                   "group_size " + std::to_string(group_size) + " is not a positive multiple of 8");
  }
  const std::int64_t out_features = packed.shape()[0];
  const std::int64_t in_features = packed.shape()[1] * 8;
  if (in_features % group_size != 0) {
    return invalid(kName, "in features " + std::to_string(in_features) +
                              " are not a multiple of group_size " + std::to_string(group_size));
  }
  COOKILLM_RETURN_IF_ERROR(
      check_shape(scales, Dims({out_features, in_features / group_size}), kName, "scales"));

  switch (backend.device()) {
  case Device::kHost: {
    // The host multiplies the checkpoint layout as it is. It is copied, so that on every backend
    // the inputs may be released once preparation has run.
    const DeviceArena::Mark start = arena.mark();
    Result<TensorView> weight = copy_into(backend, arena, packed);
    Result<TensorView> scale_copy =
        weight.is_ok() ? copy_into(backend, arena, scales) : Result<TensorView>(weight.status());
    if (!scale_copy.is_ok()) {
      COOKILLM_RETURN_IF_ERROR(arena.release_to(start));
      return scale_copy.status();
    }
    Int4Linear weights;
    weights.weight = weight.value();
    weights.scales = scale_copy.value();
    weights.in_features = in_features;
    weights.out_features = out_features;
    weights.group_size = group_size;
    return weights;
  }
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::prepare_int4_linear(static_cast<CudaBackend&>(backend), arena, packed, scales,
                                     group_size);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status int4_linear(Backend& backend, const TensorView& out, const TensorView& in,
                   const Int4Linear& weights, DeviceArena& scratch) {
  constexpr const char* kName = "int4_linear";
  COOKILLM_RETURN_IF_ERROR(require_device(backend, weights.weight, "weights"));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, in, kName, "in", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, out, kName, "out", DType::kBF16));
  const std::int64_t rows = in.shape()[0];
  COOKILLM_RETURN_IF_ERROR(check_shape(in, Dims({rows, weights.in_features}), kName, "in"));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, Dims({rows, weights.out_features}), kName, "out"));
  if (scratch.device() != backend.device()) {
    return invalid(kName, "scratch memory is on " + std::string(device_name(scratch.device())) +
                              " but the backend runs on " +
                              std::string(device_name(backend.device())));
  }

  switch (backend.device()) {
  case Device::kHost:
    host::int4_linear(out, in, weights);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::int4_linear(static_cast<CudaBackend&>(backend), out, in, weights, scratch);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
