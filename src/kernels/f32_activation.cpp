#include "kernels/f32_activation.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/f32_activation.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/f32_activation.hpp"
#endif

#include <string>

namespace cookillm {

using kernel_checks::check_shape;
using kernel_checks::check_strided_rows;
using kernel_checks::check_tensor;
using kernel_checks::invalid;
using kernel_checks::unsupported;

namespace {

Status check_contiguous_f32(const Backend& backend, const TensorView& view, const char* kernel,
                            const char* name) {
  COOKILLM_RETURN_IF_ERROR(require_device(backend, view, name));
  if (view.dtype() != DType::kF32 || !view.is_contiguous()) {
    return invalid(kernel, std::string(name) + " must be a contiguous F32 tensor");
  }
  return Status::ok();
}

} // namespace

Status swiglu_f32(Backend& backend, const TensorView& out, const TensorView& gate,
                  const TensorView& up) {
  constexpr const char* kName = "swiglu_f32";
  COOKILLM_RETURN_IF_ERROR(check_contiguous_f32(backend, out, kName, "out"));
  COOKILLM_RETURN_IF_ERROR(check_contiguous_f32(backend, gate, kName, "gate"));
  COOKILLM_RETURN_IF_ERROR(check_contiguous_f32(backend, up, kName, "up"));
  COOKILLM_RETURN_IF_ERROR(check_shape(gate, out.shape(), kName, "gate"));
  COOKILLM_RETURN_IF_ERROR(check_shape(up, out.shape(), kName, "up"));
  switch (backend.device()) {
  case Device::kHost:
    host::swiglu_f32(out, gate, up);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::swiglu_f32(static_cast<CudaBackend&>(backend), out, gate, up);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status sigmoid_mul_f32(Backend& backend, const TensorView& out, const TensorView& x,
                       const TensorView& gate) {
  constexpr const char* kName = "sigmoid_mul_f32";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, x, kName, "x", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_strided_rows(backend, gate, kName, "gate", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_shape(x, out.shape(), kName, "x"));
  COOKILLM_RETURN_IF_ERROR(check_shape(gate, out.shape(), kName, "gate"));
  switch (backend.device()) {
  case Device::kHost:
    host::sigmoid_mul_f32(out, x, gate);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::sigmoid_mul_f32(static_cast<CudaBackend&>(backend), out, x, gate);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
