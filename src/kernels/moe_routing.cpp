#include "kernels/moe_routing.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/moe_routing.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/moe_routing.hpp"
#endif

#include <string>

namespace cookillm {

using kernel_checks::check_shape;
using kernel_checks::check_tensor;
using kernel_checks::invalid;
using kernel_checks::unsupported;

Status moe_route(Backend& backend, const TensorView& ids, const TensorView& weights,
                 const TensorView& logits) {
  constexpr const char* kName = "moe_route";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, logits, kName, "logits", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, ids, kName, "ids", DType::kI32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, weights, kName, "weights", DType::kF32, 2));
  const std::int64_t experts = logits.shape()[1];
  const std::int64_t k = ids.shape()[1];
  if (experts == 0 || experts > kMoeMaxExperts) {
    return invalid(kName, std::to_string(experts) + " experts, expected 1 to " +
                              std::to_string(kMoeMaxExperts));
  }
  if (k == 0 || k > experts) {
    return invalid(kName, "cannot choose " + std::to_string(k) + " of " + std::to_string(experts) +
                              " experts");
  }
  COOKILLM_RETURN_IF_ERROR(check_shape(ids, Dims({logits.shape()[0], k}), kName, "ids"));
  COOKILLM_RETURN_IF_ERROR(check_shape(weights, ids.shape(), kName, "weights"));
  switch (backend.device()) {
  case Device::kHost:
    host::moe_route(ids, weights, logits);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::moe_route(static_cast<CudaBackend&>(backend), ids, weights, logits);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status moe_combine(Backend& backend, const TensorView& out, const TensorView& experts,
                   const TensorView& weights, const TensorView& shared,
                   const TensorView& shared_logit) {
  constexpr const char* kName = "moe_combine";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, experts, kName, "experts", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, weights, kName, "weights", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, shared, kName, "shared", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(
      check_tensor(backend, shared_logit, kName, "shared_logit", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kF32, 2));
  const std::int64_t n = experts.shape()[0];
  COOKILLM_RETURN_IF_ERROR(check_shape(weights, Dims({n, experts.shape()[1]}), kName, "weights"));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, Dims({n, experts.shape()[2]}), kName, "out"));
  COOKILLM_RETURN_IF_ERROR(check_shape(shared, out.shape(), kName, "shared"));
  COOKILLM_RETURN_IF_ERROR(check_shape(shared_logit, Dims({n, 1}), kName, "shared_logit"));
  switch (backend.device()) {
  case Device::kHost:
    host::moe_combine(out, experts, weights, shared, shared_logit);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::moe_combine(static_cast<CudaBackend&>(backend), out, experts, weights, shared,
                             shared_logit);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
