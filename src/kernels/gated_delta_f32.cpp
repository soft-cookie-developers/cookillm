#include "kernels/gated_delta_f32.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/gated_delta_f32.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/gated_delta_f32.hpp"
#endif

#include <string>

namespace cookillm {

using kernel_checks::check_shape;
using kernel_checks::check_strided_rows;
using kernel_checks::check_tensor;
using kernel_checks::invalid;
using kernel_checks::unsupported;

namespace {

Status check_slots(const Backend& backend, const TensorView& slots, std::int64_t n,
                   const char* kernel) {
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, slots, kernel, "slots", DType::kI32, 1));
  return check_shape(slots, Dims({n}), kernel, "slots");
}

// An empty history, or a contiguous F32 one of `shape`.
Status check_history(const Backend& backend, const TensorView& history, const Dims& shape,
                     const char* kernel) {
  if (history.rank() == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(
      check_tensor(backend, history, kernel, "history", DType::kF32, shape.rank()));
  return check_shape(history, shape, kernel, "history");
}

} // namespace

Status conv1d_silu_f32(Backend& backend, const TensorView& out, const TensorView& in,
                       const TensorView& state, const TensorView& weight, const TensorView& slots,
                       const TensorView& history) {
  constexpr const char* kName = "conv1d_silu_f32";
  COOKILLM_RETURN_IF_ERROR(check_strided_rows(backend, in, kName, "in", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, state, kName, "state", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, weight, kName, "weight", DType::kF32, 2));
  const std::int64_t n = in.shape()[0];
  const std::int64_t channels = in.shape()[1];
  const std::int64_t width = weight.shape()[1];
  if (width < 2) {
    return invalid(kName, "the convolution needs a width of at least 2");
  }
  COOKILLM_RETURN_IF_ERROR(check_shape(out, in.shape(), kName, "out"));
  COOKILLM_RETURN_IF_ERROR(check_shape(weight, Dims({channels, width}), kName, "weight"));
  COOKILLM_RETURN_IF_ERROR(
      check_shape(state, Dims({state.shape()[0], channels, width - 1}), kName, "state"));
  COOKILLM_RETURN_IF_ERROR(check_slots(backend, slots, n, kName));
  COOKILLM_RETURN_IF_ERROR(check_history(backend, history, Dims({n, channels, width - 1}), kName));
  switch (backend.device()) {
  case Device::kHost:
    return host::conv1d_silu_f32(out, in, state, weight, slots, history);
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::conv1d_silu_f32(static_cast<CudaBackend&>(backend), out, in, state, weight, slots,
                                 history);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status gated_delta_step_f32(Backend& backend, const TensorView& out, const TensorView& conv,
                            const TensorView& beta_alpha, const TensorView& dt_bias,
                            const TensorView& a, const TensorView& state, const TensorView& slots,
                            std::int64_t key_heads, float eps, const TensorView& history) {
  constexpr const char* kName = "gated_delta_step_f32";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, conv, kName, "conv", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, beta_alpha, kName, "beta_alpha", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, dt_bias, kName, "dt_bias", DType::kF32, 1));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, a, kName, "a", DType::kF32, 1));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, state, kName, "state", DType::kF32, 4));
  const std::int64_t n = out.shape()[0];
  const std::int64_t value_heads = out.shape()[1];
  const std::int64_t dim = out.shape()[2];
  if (key_heads <= 0 || value_heads % key_heads != 0) {
    return invalid(kName, std::to_string(value_heads) + " value heads do not divide among " +
                              std::to_string(key_heads) + " key heads");
  }
  if (dim == 0 || dim > kMaxDeltaHeadDim) {
    return invalid(kName, "head size " + std::to_string(dim) + " is outside 1 to " +
                              std::to_string(kMaxDeltaHeadDim));
  }
  if (!(eps > 0.0f)) {
    return invalid(kName, "eps must be positive");
  }
  COOKILLM_RETURN_IF_ERROR(
      check_shape(conv, Dims({n, 2 * key_heads * dim + value_heads * dim}), kName, "conv"));
  COOKILLM_RETURN_IF_ERROR(
      check_shape(beta_alpha, Dims({n, 2 * value_heads}), kName, "beta_alpha"));
  COOKILLM_RETURN_IF_ERROR(check_shape(dt_bias, Dims({value_heads}), kName, "dt_bias"));
  COOKILLM_RETURN_IF_ERROR(check_shape(a, Dims({value_heads}), kName, "a"));
  COOKILLM_RETURN_IF_ERROR(
      check_shape(state, Dims({state.shape()[0], value_heads, dim, dim}), kName, "state"));
  COOKILLM_RETURN_IF_ERROR(check_slots(backend, slots, n, kName));
  COOKILLM_RETURN_IF_ERROR(
      check_history(backend, history, Dims({n, value_heads, dim, dim}), kName));
  switch (backend.device()) {
  case Device::kHost:
    return host::gated_delta_step_f32(out, conv, beta_alpha, dt_bias, a, state, slots, key_heads,
                                      eps, history);
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::gated_delta_step_f32(static_cast<CudaBackend&>(backend), out, conv, beta_alpha,
                                      dt_bias, a, state, slots, key_heads, eps, history);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
