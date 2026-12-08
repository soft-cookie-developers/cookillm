#include "kernels/hyper_connection.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/hyper_connection.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/hyper_connection.hpp"
#endif

#include <string>

namespace cookillm {

using kernel_checks::check_shape;
using kernel_checks::check_tensor;
using kernel_checks::invalid;
using kernel_checks::unsupported;

Status hc_expand(Backend& backend, const TensorView& res, const TensorView& x) {
  constexpr const char* kName = "hc_expand";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, res, kName, "res", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, x, kName, "x", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_shape(x, Dims({res.shape()[0], res.shape()[2]}), kName, "x"));
  switch (backend.device()) {
  case Device::kHost:
    host::hc_expand(res, x);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::hc_expand(static_cast<CudaBackend&>(backend), res, x);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status hc_low_rank(Backend& backend, const TensorView& lo, const TensorView& inject,
                   const TensorView& proj, int hc) {
  constexpr const char* kName = "hc_low_rank";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, proj, kName, "proj", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, lo, kName, "lo", DType::kF32, 2));
  if (hc <= 0) {
    return invalid(kName, "hc must be positive");
  }
  const std::int64_t n = proj.shape()[0];
  const std::int64_t low_rank = lo.shape()[1];
  const bool has_inject = inject.rank() != 0;
  if (has_inject) {
    COOKILLM_RETURN_IF_ERROR(check_tensor(backend, inject, kName, "inject", DType::kF32, 2));
    COOKILLM_RETURN_IF_ERROR(check_shape(inject, Dims({n, hc}), kName, "inject"));
  }
  COOKILLM_RETURN_IF_ERROR(check_shape(lo, Dims({n, low_rank}), kName, "lo"));
  COOKILLM_RETURN_IF_ERROR(
      check_shape(proj, Dims({n, low_rank + (has_inject ? hc : 0)}), kName, "proj"));
  switch (backend.device()) {
  case Device::kHost:
    host::hc_low_rank(lo, inject, proj, hc);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::hc_low_rank(static_cast<CudaBackend&>(backend), lo, inject, proj, hc);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status hc_mix(Backend& backend, const TensorView& out, const TensorView& xn,
              const TensorView& gate) {
  constexpr const char* kName = "hc_mix";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, xn, kName, "xn", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, gate, kName, "gate", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_shape(gate, xn.shape(), kName, "gate"));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, Dims({xn.shape()[0], xn.shape()[2]}), kName, "out"));
  switch (backend.device()) {
  case Device::kHost:
    host::hc_mix(out, xn, gate);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::hc_mix(static_cast<CudaBackend&>(backend), out, xn, gate);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status hc_combine(Backend& backend, const TensorView& res, const TensorView& block,
                  const TensorView& inject) {
  constexpr const char* kName = "hc_combine";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, res, kName, "res", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, block, kName, "block", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, inject, kName, "inject", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(
      check_shape(block, Dims({res.shape()[0], res.shape()[2]}), kName, "block"));
  COOKILLM_RETURN_IF_ERROR(
      check_shape(inject, Dims({res.shape()[0], res.shape()[1]}), kName, "inject"));
  switch (backend.device()) {
  case Device::kHost:
    host::hc_combine(res, block, inject);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::hc_combine(static_cast<CudaBackend&>(backend), res, block, inject);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
