#include "kernels/norm.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/norm.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/norm.hpp"
#endif

#include <string>

namespace cookillm {

using kernel_checks::check_matrix;
using kernel_checks::check_rows;
using kernel_checks::check_shape;
using kernel_checks::invalid;
using kernel_checks::unsupported;

namespace {

Status check_norm(Backend& backend, const TensorView& out, const TensorView& in,
                  const TensorView& weight, float eps, const char* kernel) {
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, out, kernel, "out", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(check_rows(backend, in, kernel, "in", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(require_device(backend, weight, "weight"));
  if (weight.dtype() != DType::kBF16 || weight.rank() != 1 || !weight.is_contiguous()) {
    return invalid(kernel, "weight must be a contiguous BF16 vector");
  }
  const std::int64_t dim = weight.shape()[0];
  if (dim == 0) {
    return invalid(kernel, "weight is empty");
  }
  if (!(eps > 0.0f)) {
    return invalid(kernel, "eps must be positive");
  }
  COOKILLM_RETURN_IF_ERROR(check_shape(in, Dims({in.shape()[0], dim}), kernel, "in"));
  return check_shape(out, in.shape(), kernel, "out");
}

} // namespace

Status rms_norm(Backend& backend, const TensorView& out, const TensorView& in,
                const TensorView& weight, float eps) {
  constexpr const char* kName = "rms_norm";
  COOKILLM_RETURN_IF_ERROR(check_norm(backend, out, in, weight, eps, kName));
  switch (backend.device()) {
  case Device::kHost:
    host::rms_norm(out, in, weight, eps);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::rms_norm(static_cast<CudaBackend&>(backend), out, in, weight, eps);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status add_rms_norm(Backend& backend, const TensorView& out, const TensorView& residual,
                    const TensorView& in, const TensorView& weight, float eps) {
  constexpr const char* kName = "add_rms_norm";
  COOKILLM_RETURN_IF_ERROR(check_norm(backend, out, in, weight, eps, kName));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, residual, kName, "residual", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(check_shape(residual, in.shape(), kName, "residual"));
  switch (backend.device()) {
  case Device::kHost:
    host::add_rms_norm(out, residual, in, weight, eps);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::add_rms_norm(static_cast<CudaBackend&>(backend), out, residual, in, weight, eps);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status rms_norm_gated(Backend& backend, const TensorView& out, const TensorView& in,
                      const TensorView& gate, const TensorView& weight, float eps) {
  constexpr const char* kName = "rms_norm_gated";
  COOKILLM_RETURN_IF_ERROR(check_norm(backend, out, in, weight, eps, kName));
  COOKILLM_RETURN_IF_ERROR(check_rows(backend, gate, kName, "gate", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(check_shape(gate, in.shape(), kName, "gate"));
  switch (backend.device()) {
  case Device::kHost:
    host::rms_norm_gated(out, in, gate, weight, eps);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::rms_norm_gated(static_cast<CudaBackend&>(backend), out, in, gate, weight, eps);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
