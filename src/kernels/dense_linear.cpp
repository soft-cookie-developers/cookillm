#include "kernels/dense_linear.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/dense_linear.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/dense_linear.hpp"
#endif

#include <string>

namespace cookillm {

using kernel_checks::check_matrix;
using kernel_checks::invalid;
using kernel_checks::unsupported;

Status bf16_linear(Backend& backend, const TensorView& out, const TensorView& in,
                   const TensorView& weight) {
  constexpr const char* kName = "bf16_linear";
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, out, kName, "out", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, in, kName, "in", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, weight, kName, "weight", DType::kBF16));
  if (in.shape()[1] != weight.shape()[1] || out.shape()[0] != in.shape()[0] ||
      out.shape()[1] != weight.shape()[0]) {
    return invalid(kName, "out " + out.shape().to_string() + ", in " + in.shape().to_string() +
                              " and weight " + weight.shape().to_string() + " do not agree");
  }
  switch (backend.device()) {
  case Device::kHost:
    host::bf16_linear(out, in, weight);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::bf16_linear(static_cast<CudaBackend&>(backend), out, in, weight);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
