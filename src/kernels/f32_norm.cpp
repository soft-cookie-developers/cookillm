#include "kernels/f32_norm.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/ggml_matvec.hpp"
#include "kernels/host/f32_norm.hpp"
#include "kernels/host/ggml_matvec.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/f32_norm.hpp"
#endif

#include <string>

namespace cookillm {

using kernel_checks::check_shape;
using kernel_checks::check_strided_rows;
using kernel_checks::check_tensor;
using kernel_checks::invalid;
using kernel_checks::unsupported;

namespace {

Status check_eps(const char* kernel, float eps) {
  return eps > 0.0f ? Status::ok() : invalid(kernel, "eps must be positive");
}

} // namespace

Status rms_norm_f32(Backend& backend, const TensorView& out, const TensorView& in,
                    const TensorView& weight, float eps, const TensorView& q8) {
  constexpr const char* kName = "rms_norm_f32";
  COOKILLM_RETURN_IF_ERROR(check_strided_rows(backend, in, kName, "in", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, weight, kName, "weight", DType::kF32, 2));
  COOKILLM_RETURN_IF_ERROR(check_eps(kName, eps));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, in.shape(), kName, "out"));
  const std::int64_t groups = in.shape()[1];
  if (weight.shape()[1] != in.shape()[2] ||
      (weight.shape()[0] != 1 && weight.shape()[0] != groups)) {
    return invalid(kName, "weight has shape " + weight.shape().to_string() + " for rows of " +
                              in.shape().to_string());
  }
  const std::int64_t n = in.shape()[0];
  const std::int64_t width = groups * in.shape()[2];
  if (q8.rank() != 0) {
    COOKILLM_RETURN_IF_ERROR(check_q8_1_output(backend, q8, n, width, kName, "q8"));
  }
  switch (backend.device()) {
  case Device::kHost:
    host::rms_norm_f32(out, in, weight, eps);
    host::quantize_q8_1_output(q8, out);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::rms_norm_f32(static_cast<CudaBackend&>(backend), out, in, weight, eps, q8);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

Status rms_norm_sigmoid_gated_f32(Backend& backend, const TensorView& out, const TensorView& in,
                                  const TensorView& gate, const TensorView& weight, float eps) {
  constexpr const char* kName = "rms_norm_sigmoid_gated_f32";
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, in, kName, "in", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kName, "out", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_strided_rows(backend, gate, kName, "gate", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, weight, kName, "weight", DType::kF32, 1));
  COOKILLM_RETURN_IF_ERROR(check_eps(kName, eps));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, in.shape(), kName, "out"));
  COOKILLM_RETURN_IF_ERROR(check_shape(gate, in.shape(), kName, "gate"));
  COOKILLM_RETURN_IF_ERROR(check_shape(weight, Dims({in.shape()[2]}), kName, "weight"));
  switch (backend.device()) {
  case Device::kHost:
    host::rms_norm_sigmoid_gated_f32(out, in, gate, weight, eps);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::rms_norm_sigmoid_gated_f32(static_cast<CudaBackend&>(backend), out, in, gate,
                                            weight, eps);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return unsupported(kName, backend);
}

} // namespace cookillm
