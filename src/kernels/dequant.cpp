#include "kernels/dequant.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/dequant_int4.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/dequant_int4.hpp"
#endif

#include <cstdint>
#include <string>

namespace cookillm {

using kernel_checks::check_matrix;
using kernel_checks::check_shape;

Status dequantize_int4(Backend& backend, const TensorView& out, const TensorView& packed,
                       const TensorView& scales, int group_size) {
  constexpr const char* kName = "dequantize_int4";
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, out, kName, "out", DType::kF32));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, packed, kName, "packed", DType::kI32));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, scales, kName, "scales", DType::kF16));
  if (group_size <= 0 || group_size % 8 != 0) {
    return kernel_checks::invalid(kName, "group_size " + std::to_string(group_size) +
                                             " is not a positive multiple of 8");
  }

  const std::int64_t rows = out.shape()[0];
  const std::int64_t cols = out.shape()[1];
  if (cols % group_size != 0) {
    return kernel_checks::invalid(kName, "out has " + std::to_string(cols) +
                                             " columns, not a multiple of group_size " +
                                             std::to_string(group_size));
  }
  COOKILLM_RETURN_IF_ERROR(check_shape(packed, Dims({rows, cols / 8}), kName, "packed"));
  COOKILLM_RETURN_IF_ERROR(check_shape(scales, Dims({rows, cols / group_size}), kName, "scales"));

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
  return kernel_checks::invalid(kName, "no implementation for " +
                                           std::string(device_name(backend.device())) +
                                           " in this build");
}

} // namespace cookillm
