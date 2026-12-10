#include "kernels/hyper_connection.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/ggml_matvec.hpp"
#include "kernels/host/f32_norm.hpp"
#include "kernels/host/ggml_matvec.hpp"
#include "kernels/host/hyper_connection.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/hyper_connection.hpp"
#endif

#include <cstdint>
#include <string>

namespace cookillm {

using kernel_checks::check_shape;
using kernel_checks::check_tensor;
using kernel_checks::invalid;
using kernel_checks::unsupported;

namespace {

Status check_combine(const Backend& backend, const TensorView& res, const TensorView& block,
                     const TensorView& inject, const char* kName) {
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, res, kName, "res", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, block, kName, "block", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, inject, kName, "inject", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(
      check_shape(block, Dims({res.shape()[0], res.shape()[2]}), kName, "block"));
  return check_shape(inject, Dims({res.shape()[0], res.shape()[1]}), kName, "inject");
}

} // namespace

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

Status hc_pair(Backend& backend, const TensorView& out, const TensorView& shared,
               const TensorView& streams) {
  constexpr const char* kName = "hc_pair";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, streams, kName, "streams", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, shared, kName, "shared", DType::kF32, 2));
  const std::int64_t n = streams.shape()[0];
  const std::int64_t dim = streams.shape()[2];
  COOKILLM_RETURN_IF_ERROR(check_shape(shared, Dims({n, dim}), kName, "shared"));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, Dims({n, streams.shape()[1], 2 * dim}), kName, "out"));
  switch (backend.device()) {
  case Device::kHost:
    host::hc_pair(out, shared, streams);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::hc_pair(static_cast<CudaBackend&>(backend), out, shared, streams);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status hc_low_rank(Backend& backend, const TensorView& lo, const TensorView& inject,
                   const TensorView& proj, int hc, const TensorView& lo_q8) {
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
  if (lo_q8.rank() != 0) {
    COOKILLM_RETURN_IF_ERROR(check_q8_1_output(backend, lo_q8, n, low_rank, kName, "lo_q8"));
  }
  switch (backend.device()) {
  case Device::kHost:
    host::hc_low_rank(lo, inject, proj, hc);
    host::quantize_q8_1_output(lo_q8, lo);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::hc_low_rank(static_cast<CudaBackend&>(backend), lo, inject, proj, hc, lo_q8);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status hc_mix(Backend& backend, const TensorView& out, const TensorView& xn, const TensorView& gate,
              const TensorView& q8) {
  constexpr const char* kName = "hc_mix";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, xn, kName, "xn", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, gate, kName, "gate", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_shape(gate, xn.shape(), kName, "gate"));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, Dims({xn.shape()[0], xn.shape()[2]}), kName, "out"));
  if (q8.rank() != 0) {
    COOKILLM_RETURN_IF_ERROR(
        check_q8_1_output(backend, q8, xn.shape()[0], xn.shape()[2], kName, "q8"));
  }
  switch (backend.device()) {
  case Device::kHost:
    host::hc_mix(out, xn, gate);
    host::quantize_q8_1_output(q8, out);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::hc_mix(static_cast<CudaBackend&>(backend), out, xn, gate, q8);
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
  COOKILLM_RETURN_IF_ERROR(check_combine(backend, res, block, inject, kName));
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

Status hc_combine_norm(Backend& backend, const TensorView& res, const TensorView& block,
                       const TensorView& inject, const TensorView& xn, const TensorView& weight,
                       float eps, const TensorView& xn_q8) {
  constexpr const char* kName = "hc_combine_norm";
  COOKILLM_RETURN_IF_ERROR(check_combine(backend, res, block, inject, kName));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, xn, kName, "xn", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_shape(xn, res.shape(), kName, "xn"));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, weight, kName, "weight", DType::kF32, 2));
  const std::int64_t n = res.shape()[0];
  const std::int64_t hc = res.shape()[1];
  const std::int64_t dim = res.shape()[2];
  if (weight.shape()[1] != dim || (weight.shape()[0] != 1 && weight.shape()[0] != hc)) {
    return invalid(kName, "weight has shape " + weight.shape().to_string() + " for streams of " +
                              res.shape().to_string());
  }
  if (!(eps > 0.0f)) {
    return invalid(kName, "eps must be positive");
  }
  if (xn_q8.rank() != 0) {
    COOKILLM_RETURN_IF_ERROR(check_q8_1_output(backend, xn_q8, n, hc * dim, kName, "xn_q8"));
  }
  switch (backend.device()) {
  case Device::kHost:
    host::hc_combine(res, block, inject);
    host::rms_norm_f32(xn, res, weight, eps);
    host::quantize_q8_1_output(xn_q8, xn);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::hc_combine_norm(static_cast<CudaBackend&>(backend), res, block, inject, xn, weight,
                                 eps, xn_q8);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
