#include "kernels/f32_norm_rope.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/f32_norm.hpp"
#include "kernels/host/f32_rope.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/f32_norm_rope.hpp"
#endif

#include <string>

namespace cookillm {

using kernel_checks::check_shape;
using kernel_checks::check_strided_rows;
using kernel_checks::check_tensor;
using kernel_checks::invalid;
using kernel_checks::unsupported;

Status rms_norm_rope_f32(Backend& backend, const TensorView& out, const TensorView& in,
                         const TensorView& weight, float eps, const TensorView& positions,
                         std::int64_t rotary_dim, float base) {
  constexpr const char* kName = "rms_norm_rope_f32";
  COOKILLM_RETURN_IF_ERROR(check_strided_rows(backend, in, kName, "in", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, weight, kName, "weight", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, positions, kName, "positions", DType::kI32, 1));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, in.shape(), kName, "out"));
  const std::int64_t n = in.shape()[0];
  const std::int64_t heads = in.shape()[1];
  const std::int64_t dim = in.shape()[2];
  COOKILLM_RETURN_IF_ERROR(check_shape(positions, Dims({n}), kName, "positions"));
  if (weight.shape()[1] != dim || (weight.shape()[0] != 1 && weight.shape()[0] != heads)) {
    return invalid(kName, "weight has shape " + weight.shape().to_string() + " for heads of " +
                              in.shape().to_string());
  }
  if (!(eps > 0.0f) || !(base > 0.0f)) {
    return invalid(kName, "eps and base must be positive");
  }
  if (rotary_dim <= 0 || rotary_dim % 2 != 0 || rotary_dim > dim) {
    return invalid(kName, "rotary_dim " + std::to_string(rotary_dim) +
                              " is not a positive even count within the head");
  }
  switch (backend.device()) {
  case Device::kHost:
    host::rms_norm_f32(out, in, weight, eps);
    host::rope_neox_f32(out, positions, rotary_dim, base);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::rms_norm_rope_f32(static_cast<CudaBackend&>(backend), out, in, weight, eps,
                                   positions, rotary_dim, base);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
