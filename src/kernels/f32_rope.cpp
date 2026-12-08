#include "kernels/f32_rope.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/f32_rope.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/f32_rope.hpp"
#endif

#include <string>

namespace cookillm {

using kernel_checks::check_shape;
using kernel_checks::check_tensor;
using kernel_checks::invalid;
using kernel_checks::unsupported;

Status rope_neox_f32(Backend& backend, const TensorView& x, const TensorView& positions,
                     std::int64_t rotary_dim, float base) {
  constexpr const char* kName = "rope_neox_f32";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, x, kName, "x", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, positions, kName, "positions", DType::kI32, 1));
  COOKILLM_RETURN_IF_ERROR(check_shape(positions, Dims({x.shape()[0]}), kName, "positions"));
  if (rotary_dim <= 0 || rotary_dim % 2 != 0 || rotary_dim > x.shape()[2]) {
    return invalid(kName, "rotary_dim " + std::to_string(rotary_dim) +
                              " is not a positive even count within the head");
  }
  if (!(base > 0.0f)) {
    return invalid(kName, "base must be positive");
  }
  switch (backend.device()) {
  case Device::kHost:
    host::rope_neox_f32(x, positions, rotary_dim, base);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::rope_neox_f32(static_cast<CudaBackend&>(backend), x, positions, rotary_dim, base);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
