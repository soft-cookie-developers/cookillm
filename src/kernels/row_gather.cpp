#include "kernels/row_gather.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/row_gather.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/row_gather.hpp"
#endif

#include <string>

namespace cookillm {

using kernel_checks::check_matrix;
using kernel_checks::check_shape;
using kernel_checks::check_tensor;
using kernel_checks::invalid;

Status gather_rows_f32(Backend& backend, const TensorView& out, const TensorView& in,
                       const TensorView& rows) {
  constexpr const char* kName = "gather_rows_f32";
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, in, kName, "in", DType::kF32));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, out, kName, "out", DType::kF32));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, rows, kName, "rows", DType::kI32, 1));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, Dims({rows.shape()[0], in.shape()[1]}), kName, "out"));
  switch (backend.device()) {
  case Device::kHost:
    host::gather_rows_f32(out, in, rows);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::gather_rows_f32(static_cast<CudaBackend&>(backend), out, in, rows);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return invalid(kName, "no implementation for " + std::string(device_name(backend.device())) +
                            " in this build");
}

} // namespace cookillm
