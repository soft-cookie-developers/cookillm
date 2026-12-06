#include "kernels/elementwise.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/elementwise.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/elementwise.hpp"
#endif

#include <string>

namespace cookillm {

using kernel_checks::check_shape;
using kernel_checks::invalid;

namespace {

Status check_operand(const Backend& backend, const TensorView& view, const char* kernel,
                     const char* name) {
  COOKILLM_RETURN_IF_ERROR(require_device(backend, view, name));
  if (view.dtype() != DType::kBF16) {
    return invalid(kernel, std::string(name) + " is " + std::string(dtype_name(view.dtype())) +
                               ", expected BF16");
  }
  if (!view.is_contiguous()) {
    return invalid(kernel, std::string(name) + " is not contiguous");
  }
  return Status::ok();
}

Status check_operands(const Backend& backend, const TensorView& out, const TensorView& a,
                      const TensorView& b, const char* kernel, const char* a_name,
                      const char* b_name) {
  COOKILLM_RETURN_IF_ERROR(check_operand(backend, out, kernel, "out"));
  COOKILLM_RETURN_IF_ERROR(check_operand(backend, a, kernel, a_name));
  COOKILLM_RETURN_IF_ERROR(check_operand(backend, b, kernel, b_name));
  COOKILLM_RETURN_IF_ERROR(check_shape(a, out.shape(), kernel, a_name));
  return check_shape(b, out.shape(), kernel, b_name);
}

Status unsupported(const char* kernel, const Backend& backend) {
  return invalid(kernel, "no implementation for " + std::string(device_name(backend.device())) +
                             " in this build");
}

} // namespace

Status silu_mul(Backend& backend, const TensorView& out, const TensorView& gate,
                const TensorView& up) {
  constexpr const char* kName = "silu_mul";
  COOKILLM_RETURN_IF_ERROR(check_operands(backend, out, gate, up, kName, "gate", "up"));
  switch (backend.device()) {
  case Device::kHost:
    host::silu_mul(out, gate, up);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::silu_mul(static_cast<CudaBackend&>(backend), out, gate, up);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status sigmoid_gate_mul(Backend& backend, const TensorView& out, const TensorView& x,
                        const TensorView& gate) {
  constexpr const char* kName = "sigmoid_gate_mul";
  COOKILLM_RETURN_IF_ERROR(check_operand(backend, out, kName, "out"));
  COOKILLM_RETURN_IF_ERROR(check_operand(backend, x, kName, "x"));
  if (out.rank() != 2) {
    return invalid(kName, "out has shape " + out.shape().to_string() + ", expected rank 2");
  }
  COOKILLM_RETURN_IF_ERROR(check_shape(x, out.shape(), kName, "x"));
  COOKILLM_RETURN_IF_ERROR(kernel_checks::check_rows(backend, gate, kName, "gate", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(check_shape(gate, out.shape(), kName, "gate"));
  switch (backend.device()) {
  case Device::kHost:
    host::sigmoid_gate_mul(out, x, gate);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::sigmoid_gate_mul(static_cast<CudaBackend&>(backend), out, x, gate);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status add(Backend& backend, const TensorView& out, const TensorView& a, const TensorView& b) {
  constexpr const char* kName = "add";
  COOKILLM_RETURN_IF_ERROR(check_operands(backend, out, a, b, kName, "a", "b"));
  switch (backend.device()) {
  case Device::kHost:
    host::add(out, a, b);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::add(static_cast<CudaBackend&>(backend), out, a, b);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
