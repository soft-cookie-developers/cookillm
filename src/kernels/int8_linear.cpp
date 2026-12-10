#include "kernels/int8_linear.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/int8_linear.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/int8_linear.hpp"
#endif

#include <string>

namespace cookillm {

using kernel_checks::check_matrix;
using kernel_checks::check_shape;
using kernel_checks::invalid;
using kernel_checks::unsupported;

Result<Int8Linear> make_int8_linear(const Backend& backend, const TensorView& weight,
                                    const TensorView& scales, int group_size) {
  constexpr const char* kName = "make_int8_linear";
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, weight, kName, "weight", DType::kI32));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, scales, kName, "scales", DType::kF16));
  const std::int64_t in_features = weight.shape()[1] * 4;
  if (group_size <= 0 || group_size % 4 != 0 || in_features % group_size != 0) {
    return invalid(kName, "group_size " + std::to_string(group_size) +
                              " is not a positive multiple of 4 that divides " +
                              std::to_string(in_features) + " in features");
  }
  COOKILLM_RETURN_IF_ERROR(
      check_shape(scales, Dims({weight.shape()[0], in_features / group_size}), kName, "scales"));
  Int8Linear linear;
  linear.weight = weight;
  linear.scales = scales;
  linear.in_features = in_features;
  linear.out_features = weight.shape()[0];
  linear.group_size = group_size;
  return linear;
}

Status int8_linear(Backend& backend, const TensorView& out, const TensorView& in,
                   const Int8Linear& weights) {
  constexpr const char* kName = "int8_linear";
  COOKILLM_RETURN_IF_ERROR(require_device(backend, weights.weight, "weights"));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, in, kName, "in", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, out, kName, "out", DType::kBF16));
  const std::int64_t rows = in.shape()[0];
  COOKILLM_RETURN_IF_ERROR(check_shape(in, Dims({rows, weights.in_features}), kName, "in"));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, Dims({rows, weights.out_features}), kName, "out"));
  switch (backend.device()) {
  case Device::kHost:
    host::int8_linear(out, in, weights);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::int8_linear(static_cast<CudaBackend&>(backend), out, in, weights);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
