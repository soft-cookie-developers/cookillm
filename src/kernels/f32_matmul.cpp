#include "kernels/f32_matmul.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/f32_linear.hpp"
#include "kernels/host/f32_matmul.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/f32_matmul.hpp"
#endif

#include <cstdint>
#include <string>

namespace cookillm {

using kernel_checks::check_matrix;
using kernel_checks::check_rows;
using kernel_checks::check_shape;
using kernel_checks::check_tensor;
using kernel_checks::invalid;
using kernel_checks::unsupported;

std::int64_t f32_matmul_workspace_bytes(const Backend& backend, DType dtype, std::int64_t n,
                                        std::int64_t cols) {
  switch (backend.device()) {
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::f32_matmul_workspace_bytes(dtype, n, cols);
#else
    (void)dtype;
    (void)n;
    (void)cols;
    break;
#endif
  case Device::kHost:
  case Device::kMetal:
    break;
  }
  return 0;
}

Status f32_matmul(Backend& backend, const TensorView& out, const TensorView& in,
                  const TensorView& weight, const TensorView& workspace) {
  constexpr const char* kName = "f32_matmul";
  if (weight.dtype() != DType::kBF16 && weight.dtype() != DType::kF32) {
    return invalid(kName, "weight is " + std::string(dtype_name(weight.dtype())) +
                              ", expected BF16 or F32");
  }
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, weight, kName, "weight", weight.dtype()));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, in, kName, "in", DType::kF32));
  COOKILLM_RETURN_IF_ERROR(check_rows(backend, out, kName, "out", DType::kF32));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, workspace, kName, "workspace", DType::kU8, 1));
  const std::int64_t n = in.shape()[0];
  const std::int64_t cols = weight.shape()[1];
  if (n <= kF32LinearMaxCols) {
    return invalid(kName, "in has " + std::to_string(n) + " rows; f32_linear takes up to " +
                              std::to_string(kF32LinearMaxCols));
  }
  COOKILLM_RETURN_IF_ERROR(check_shape(in, Dims({n, cols}), kName, "in"));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, Dims({n, weight.shape()[0]}), kName, "out"));
  const auto out_start = reinterpret_cast<std::uintptr_t>(out.data()) / sizeof(float);
  if (out_start % kF32MatmulOutAlign != 0 || out.strides()[0] % kF32MatmulOutAlign != 0) {
    return invalid(kName, "out must start and have rows spaced at multiples of " +
                              std::to_string(kF32MatmulOutAlign) + " floats");
  }
  const std::int64_t needed = f32_matmul_workspace_bytes(backend, weight.dtype(), n, cols);
  if (workspace.shape()[0] < needed) {
    return invalid(kName, "workspace holds " + std::to_string(workspace.shape()[0]) + " bytes, " +
                              std::to_string(needed) + " needed");
  }
  switch (backend.device()) {
  case Device::kHost:
    host::f32_matmul(out, in, weight);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::f32_matmul(static_cast<CudaBackend&>(backend), out, in, weight, workspace);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
