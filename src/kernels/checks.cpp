#include "kernels/checks.hpp"

namespace cookillm::kernel_checks {

Status invalid(const char* kernel, const std::string& what) {
  return Status(StatusCode::kInvalidArgument, std::string(kernel) + ": " + what);
}

Status check_matrix(const Backend& backend, const TensorView& view, const char* kernel,
                    const char* name, DType dtype) {
  COOKILLM_RETURN_IF_ERROR(require_device(backend, view, name));
  if (view.dtype() != dtype) {
    return invalid(kernel, std::string(name) + " is " + std::string(dtype_name(view.dtype())) +
                               ", expected " + std::string(dtype_name(dtype)));
  }
  if (view.rank() != 2) {
    return invalid(kernel, std::string(name) + " has shape " + view.shape().to_string() +
                               ", expected rank 2");
  }
  if (!view.is_contiguous()) {
    return invalid(kernel, std::string(name) + " is not contiguous");
  }
  return Status::ok();
}

Status check_rows(const Backend& backend, const TensorView& view, const char* kernel,
                  const char* name, DType dtype) {
  COOKILLM_RETURN_IF_ERROR(require_device(backend, view, name));
  if (view.dtype() != dtype) {
    return invalid(kernel, std::string(name) + " is " + std::string(dtype_name(view.dtype())) +
                               ", expected " + std::string(dtype_name(dtype)));
  }
  if (view.rank() != 2) {
    return invalid(kernel, std::string(name) + " has shape " + view.shape().to_string() +
                               ", expected rank 2");
  }
  if (view.shape()[1] > 1 && view.strides()[1] != 1) {
    return invalid(kernel, std::string(name) + " does not have adjacent elements within a row");
  }
  if (view.shape()[0] > 1 && view.strides()[0] < view.shape()[1]) {
    return invalid(kernel, std::string(name) + " has rows that overlap");
  }
  return Status::ok();
}

Status check_shape(const TensorView& view, const Dims& expected, const char* kernel,
                   const char* name) {
  if (view.shape() == expected) {
    return Status::ok();
  }
  return invalid(kernel, std::string(name) + " has shape " + view.shape().to_string() +
                             ", expected " + expected.to_string());
}

Status check_tensor(const Backend& backend, const TensorView& view, const char* kernel,
                    const char* name, DType dtype, int rank) {
  COOKILLM_RETURN_IF_ERROR(require_device(backend, view, name));
  if (view.dtype() != dtype) {
    return invalid(kernel, std::string(name) + " is " + std::string(dtype_name(view.dtype())) +
                               ", expected " + std::string(dtype_name(dtype)));
  }
  if (view.rank() != rank) {
    return invalid(kernel, std::string(name) + " has shape " + view.shape().to_string() +
                               ", expected rank " + std::to_string(rank));
  }
  if (!view.is_contiguous()) {
    return invalid(kernel, std::string(name) + " is not contiguous");
  }
  return Status::ok();
}

Status check_strided_rows(const Backend& backend, const TensorView& view, const char* kernel,
                          const char* name, DType dtype, int rank) {
  COOKILLM_RETURN_IF_ERROR(require_device(backend, view, name));
  if (view.dtype() != dtype) {
    return invalid(kernel, std::string(name) + " is " + std::string(dtype_name(view.dtype())) +
                               ", expected " + std::string(dtype_name(dtype)));
  }
  if (view.rank() != rank) {
    return invalid(kernel, std::string(name) + " has shape " + view.shape().to_string() +
                               ", expected rank " + std::to_string(rank));
  }
  if (rank > 0 && view.shape()[rank - 1] > 1 && view.strides()[rank - 1] != 1) {
    return invalid(kernel, std::string(name) + " must hold the values of each row adjacent");
  }
  return Status::ok();
}

Status unsupported(const char* kernel, const Backend& backend) {
  return invalid(kernel, "no implementation for " + std::string(device_name(backend.device())) +
                             " in this build");
}

} // namespace cookillm::kernel_checks
