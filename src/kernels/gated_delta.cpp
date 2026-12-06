#include "kernels/gated_delta.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/gated_delta.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/gated_delta.hpp"
#endif

#include <string>

namespace cookillm {

using kernel_checks::check_matrix;
using kernel_checks::check_rows;
using kernel_checks::check_shape;
using kernel_checks::check_tensor;
using kernel_checks::invalid;
using kernel_checks::unsupported;

Status causal_conv1d_update(Backend& backend, const TensorView& out, const TensorView& in,
                            const TensorView& state, const TensorView& weight,
                            const TensorView& slots) {
  constexpr const char* kName = "causal_conv1d_update";
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, out, kName, "out", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(check_rows(backend, in, kName, "in", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(check_shape(in, out.shape(), kName, "in"));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, weight, kName, "weight", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, state, kName, "state", DType::kBF16, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, slots, kName, "slots", DType::kI32, 1));
  const std::int64_t tokens = out.shape()[0];
  const std::int64_t channels = out.shape()[1];
  const std::int64_t width = weight.shape()[1];
  if (width < 2 || width > kMaxConvWidth) {
    return invalid(kName, "width " + std::to_string(width) + " is outside 2.." +
                              std::to_string(kMaxConvWidth));
  }
  COOKILLM_RETURN_IF_ERROR(check_shape(weight, Dims({channels, width}), kName, "weight"));
  COOKILLM_RETURN_IF_ERROR(
      check_shape(state, Dims({state.shape()[0], channels, width - 1}), kName, "state"));
  COOKILLM_RETURN_IF_ERROR(check_shape(slots, Dims({tokens}), kName, "slots"));
  switch (backend.device()) {
  case Device::kHost:
    return host::causal_conv1d_update(out, in, state, weight, slots);
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::causal_conv1d_update(static_cast<CudaBackend&>(backend), out, in, state, weight,
                                      slots);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status gated_delta_rule_decode(Backend& backend, const TensorView& out, const TensorView& qkv,
                               const TensorView& a, const TensorView& b, const TensorView& a_log,
                               const TensorView& dt_bias, const TensorView& state,
                               const TensorView& slots, float scale) {
  constexpr const char* kName = "gated_delta_rule_decode";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kBF16, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, state, kName, "state", DType::kF32, 4));
  COOKILLM_RETURN_IF_ERROR(check_rows(backend, qkv, kName, "qkv", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, a, kName, "a", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, b, kName, "b", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, a_log, kName, "a_log", DType::kBF16, 1));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, dt_bias, kName, "dt_bias", DType::kBF16, 1));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, slots, kName, "slots", DType::kI32, 1));
  const std::int64_t tokens = out.shape()[0];
  const std::int64_t value_heads = out.shape()[1];
  const std::int64_t value_dim = out.shape()[2];
  const std::int64_t key_dim = state.shape()[3];
  COOKILLM_RETURN_IF_ERROR(check_shape(
      state, Dims({state.shape()[0], value_heads, value_dim, key_dim}), kName, "state"));
  if (key_dim <= 0 || key_dim > kMaxDeltaKeyDim) {
    return invalid(kName, "key_dim " + std::to_string(key_dim) + " is outside 1.." +
                              std::to_string(kMaxDeltaKeyDim));
  }
  const std::int64_t qk_width = qkv.shape()[1] - value_heads * value_dim;
  const std::int64_t key_heads = qk_width / (2 * key_dim);
  if (qkv.shape()[0] != tokens || key_heads <= 0 || qk_width != 2 * key_heads * key_dim ||
      value_heads % key_heads != 0) {
    return invalid(kName, "qkv has shape " + qkv.shape().to_string() + ", which does not hold " +
                              std::to_string(value_heads) + " value heads of " +
                              std::to_string(value_dim) +
                              " after q and k in a whole number of key heads of " +
                              std::to_string(key_dim) + " that divides them");
  }
  for (const auto& [view, name] : {std::pair{&a, "a"}, std::pair{&b, "b"}}) {
    COOKILLM_RETURN_IF_ERROR(check_shape(*view, Dims({tokens, value_heads}), kName, name));
  }
  for (const auto& [view, name] : {std::pair{&a_log, "a_log"}, std::pair{&dt_bias, "dt_bias"}}) {
    COOKILLM_RETURN_IF_ERROR(check_shape(*view, Dims({value_heads}), kName, name));
  }
  COOKILLM_RETURN_IF_ERROR(check_shape(slots, Dims({tokens}), kName, "slots"));
  switch (backend.device()) {
  case Device::kHost:
    return host::gated_delta_rule_decode(out, qkv, a, b, a_log, dt_bias, state, slots, key_heads,
                                         scale);
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::gated_delta_rule_decode(static_cast<CudaBackend&>(backend), out, qkv, a, b, a_log,
                                         dt_bias, state, slots, key_heads, scale);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
