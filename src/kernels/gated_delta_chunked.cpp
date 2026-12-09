#include "kernels/gated_delta_chunked.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/gated_delta_chunked.hpp"
#endif

#include <cstdint>
#include <string>

namespace cookillm {

using kernel_checks::check_shape;
using kernel_checks::check_strided_rows;
using kernel_checks::check_tensor;
using kernel_checks::invalid;
using kernel_checks::unsupported;

namespace {

// The kernels read q, k and v as float4: each row's start and the spacing of rows are multiples
// of four floats.
constexpr std::int64_t kVectorFloats = 4;

bool vector_aligned(const TensorView& view) {
  return reinterpret_cast<std::uintptr_t>(view.data()) % (kVectorFloats * sizeof(float)) == 0 &&
         view.strides()[0] % kVectorFloats == 0;
}

} // namespace

bool gated_delta_chunked_supported(Backend& backend, std::int64_t key_heads,
                                   std::int64_t value_heads, std::int64_t dim) {
#if COOKILLM_WITH_CUDA
  if (backend.device() == Device::kCuda) {
    return cuda::gated_delta_chunked_supported(key_heads, value_heads, dim);
  }
#else
  (void)key_heads;
  (void)value_heads;
  (void)dim;
#endif
  (void)backend;
  return false;
}

std::int64_t gated_delta_chunked_workspace_bytes(std::int64_t n, std::int64_t key_heads,
                                                 std::int64_t value_heads, std::int64_t dim) {
#if COOKILLM_WITH_CUDA
  return cuda::gated_delta_chunked_workspace_bytes(n, key_heads, value_heads, dim);
#else
  (void)n;
  (void)key_heads;
  (void)value_heads;
  (void)dim;
  return 0;
#endif
}

Status gated_delta_chunked_f32(Backend& backend, const TensorView& out, const TensorView& conv,
                               const TensorView& beta_alpha, const TensorView& dt_bias,
                               const TensorView& a, const TensorView& state,
                               const TensorView& slots, std::int64_t key_heads, float eps,
                               const TensorView& workspace) {
  constexpr const char* kName = "gated_delta_chunked_f32";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_strided_rows(backend, conv, kName, "conv", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, beta_alpha, kName, "beta_alpha", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, dt_bias, kName, "dt_bias", DType::kF32, 1));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, a, kName, "a", DType::kF32, 1));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, state, kName, "state", DType::kF32, 4));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, slots, kName, "slots", DType::kI32, 1));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, workspace, kName, "workspace", DType::kU8, 1));
  const std::int64_t n = out.shape()[0];
  const std::int64_t value_heads = out.shape()[1];
  const std::int64_t dim = out.shape()[2];
  if (n < kGatedDeltaChunkedMinTokens) {
    return invalid(kName, std::to_string(n) + " tokens are fewer than the " +
                              std::to_string(kGatedDeltaChunkedMinTokens) + " the kernel takes");
  }
  if (!gated_delta_chunked_supported(backend, key_heads, value_heads, dim)) {
    return invalid(kName, std::to_string(key_heads) + " key heads and " +
                              std::to_string(value_heads) + " value heads of " +
                              std::to_string(dim) + " values do not run on this device");
  }
  if (!(eps > 0.0f)) {
    return invalid(kName, "eps must be positive");
  }
  COOKILLM_RETURN_IF_ERROR(
      check_shape(conv, Dims({n, 2 * key_heads * dim + value_heads * dim}), kName, "conv"));
  if (!vector_aligned(conv)) {
    return invalid(kName, "conv's rows do not start on 16-byte boundaries");
  }
  COOKILLM_RETURN_IF_ERROR(
      check_shape(beta_alpha, Dims({n, 2 * value_heads}), kName, "beta_alpha"));
  COOKILLM_RETURN_IF_ERROR(check_shape(dt_bias, Dims({value_heads}), kName, "dt_bias"));
  COOKILLM_RETURN_IF_ERROR(check_shape(a, Dims({value_heads}), kName, "a"));
  COOKILLM_RETURN_IF_ERROR(
      check_shape(state, Dims({state.shape()[0], value_heads, dim, dim}), kName, "state"));
  if (slots.shape()[0] < 1) {
    return invalid(kName, "slots is empty");
  }
  const std::int64_t needed = gated_delta_chunked_workspace_bytes(n, key_heads, value_heads, dim);
  if (workspace.shape()[0] < needed) {
    return invalid(kName, "workspace holds " + std::to_string(workspace.shape()[0]) + " bytes, " +
                              std::to_string(needed) + " are needed");
  }
#if COOKILLM_WITH_CUDA
  return cuda::gated_delta_chunked_f32(static_cast<CudaBackend&>(backend), out, conv, beta_alpha,
                                       dt_bias, a, state, slots, key_heads, eps, workspace);
#else
  return unsupported(kName, backend);
#endif
}

} // namespace cookillm
