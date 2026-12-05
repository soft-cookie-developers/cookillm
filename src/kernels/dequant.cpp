#include "kernels/dequant.hpp"

#include "cookillm/config.hpp"
#include "kernels/host/dequant_int4.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/dequant_int4.hpp"
#endif

#include <string>

namespace cookillm {
namespace {

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "dequantize_int4: " + what);
}

Status check_tensor(const Backend& backend, const TensorView& view, const char* name, DType dtype) {
  COOKILLM_RETURN_IF_ERROR(require_device(backend, view, name));
  if (view.dtype() != dtype) {
    return invalid(std::string(name) + " is " + std::string(dtype_name(view.dtype())) +
                   ", expected " + std::string(dtype_name(dtype)));
  }
  if (view.rank() != 2) {
    return invalid(std::string(name) + " has shape " + view.shape().to_string() +
                   ", expected rank 2");
  }
  if (!view.is_contiguous()) {
    return invalid(std::string(name) + " is not contiguous");
  }
  return Status::ok();
}

} // namespace

Status dequantize_int4(Backend& backend, const TensorView& out, const TensorView& packed,
                       const TensorView& scales, int group_size) {
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, "out", DType::kF32));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, packed, "packed", DType::kI32));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, scales, "scales", DType::kF16));
  if (group_size <= 0 || group_size % 8 != 0) {
    return invalid("group_size " + std::to_string(group_size) + " is not a positive multiple of 8");
  }

  const std::int64_t rows = out.shape()[0];
  const std::int64_t cols = out.shape()[1];
  if (cols % group_size != 0) {
    return invalid("out has " + std::to_string(cols) + " columns, not a multiple of group_size " +
                   std::to_string(group_size));
  }
  if (packed.shape() != Dims({rows, cols / 8})) {
    return invalid("packed has shape " + packed.shape().to_string() + " but out " +
                   out.shape().to_string() + " needs " + Dims({rows, cols / 8}).to_string());
  }
  if (scales.shape() != Dims({rows, cols / group_size})) {
    return invalid("scales has shape " + scales.shape().to_string() + " but out " +
                   out.shape().to_string() + " needs " +
                   Dims({rows, cols / group_size}).to_string());
  }

  switch (backend.device()) {
  case Device::kHost:
    host::dequantize_int4(out, packed, scales, group_size);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::dequantize_int4(static_cast<CudaBackend&>(backend), out, packed, scales,
                                 group_size);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return invalid("no implementation for " + std::string(device_name(backend.device())) +
                 " in this build");
}

} // namespace cookillm
