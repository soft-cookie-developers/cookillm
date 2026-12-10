#include "kernels/f32_linear.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/f32_linear.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/f32_linear.hpp"
#endif

#include <string>

namespace cookillm {

using kernel_checks::check_matrix;
using kernel_checks::check_shape;
using kernel_checks::invalid;
using kernel_checks::unsupported;

Status f32_linear(Backend& backend, const TensorView& out, const TensorView& in,
                  const TensorView& weight) {
  constexpr const char* kName = "f32_linear";
  if (weight.dtype() != DType::kBF16 && weight.dtype() != DType::kF32) {
    return invalid(kName, "weight is " + std::string(dtype_name(weight.dtype())) +
                              ", expected BF16 or F32");
  }
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, weight, kName, "weight", weight.dtype()));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, in, kName, "in", DType::kF32));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, out, kName, "out", DType::kF32));
  const std::int64_t n = in.shape()[0];
  if (n > kF32LinearMaxCols) {
    return invalid(kName, "in has " + std::to_string(n) + " rows, more than " +
                              std::to_string(kF32LinearMaxCols));
  }
  COOKILLM_RETURN_IF_ERROR(check_shape(in, Dims({n, weight.shape()[1]}), kName, "in"));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, Dims({n, weight.shape()[0]}), kName, "out"));
  switch (backend.device()) {
  case Device::kHost:
    host::f32_linear(out, in, weight);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::f32_linear(static_cast<CudaBackend&>(backend), out, in, weight);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
