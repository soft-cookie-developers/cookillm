#include "kernels/dequant.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/dequant_int4.hpp"
#include "kernels/host/ggml_dequant.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/dequant_int4.hpp"
#include "kernels/cuda/ggml_dequant.hpp"
#endif

#include <cstdint>
#include <optional>
#include <string>

namespace cookillm {

using kernel_checks::check_matrix;
using kernel_checks::check_shape;

Status dequantize_int4(Backend& backend, const TensorView& out, const TensorView& packed,
                       const TensorView& scales, int group_size) {
  constexpr const char* kName = "dequantize_int4";
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, out, kName, "out", DType::kF32));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, packed, kName, "packed", DType::kI32));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, scales, kName, "scales", DType::kF16));
  if (group_size <= 0 || group_size % 8 != 0) {
    return kernel_checks::invalid(kName, "group_size " + std::to_string(group_size) +
                                             " is not a positive multiple of 8");
  }

  const std::int64_t rows = out.shape()[0];
  const std::int64_t cols = out.shape()[1];
  if (cols % group_size != 0) {
    return kernel_checks::invalid(kName, "out has " + std::to_string(cols) +
                                             " columns, not a multiple of group_size " +
                                             std::to_string(group_size));
  }
  COOKILLM_RETURN_IF_ERROR(check_shape(packed, Dims({rows, cols / 8}), kName, "packed"));
  COOKILLM_RETURN_IF_ERROR(check_shape(scales, Dims({rows, cols / group_size}), kName, "scales"));

  switch (backend.device()) {
  case Device::kHost:
    host::dequantize_int4(out, packed, scales, group_size);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::dequantize_int4(static_cast<CudaBackend&>(backend), out, packed, scales,
                                 group_size);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return kernel_checks::invalid(kName, "no implementation for " +
                                           std::string(device_name(backend.device())) +
                                           " in this build");
}

bool dequantize_ggml_supports(GgmlType type) {
  switch (type) {
  case GgmlType::kQ8_0:
  case GgmlType::kQ4_K:
  case GgmlType::kQ5_K:
  case GgmlType::kQ6_K:
  case GgmlType::kIQ1_M:
  case GgmlType::kIQ2_XXS:
  case GgmlType::kIQ2_XS:
  case GgmlType::kIQ2_S:
  case GgmlType::kIQ3_XXS:
  case GgmlType::kIQ3_S:
  case GgmlType::kIQ4_XS:
    return true;
  default:
    return false;
  }
}

Status dequantize_ggml(Backend& backend, const TensorView& out, const TensorView& blocks,
                       GgmlType type) {
  constexpr const char* kName = "dequantize_ggml";
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, out, kName, "out", DType::kF32));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, blocks, kName, "blocks", DType::kU8));
  if (!dequantize_ggml_supports(type)) {
    return kernel_checks::invalid(kName, std::string(ggml_type_name(type)) + " is not supported");
  }
  const std::int64_t rows = out.shape()[0];
  const std::int64_t cols = out.shape()[1];
  const std::optional<std::uint64_t> row_bytes =
      ggml_row_bytes(type, static_cast<std::uint64_t>(cols));
  if (!row_bytes) {
    return kernel_checks::invalid(kName, "out has " + std::to_string(cols) +
                                             " columns, not a multiple of the " +
                                             std::string(ggml_type_name(type)) + " block of " +
                                             std::to_string(ggml_block_size(type)));
  }
  COOKILLM_RETURN_IF_ERROR(
      check_shape(blocks, Dims({rows, static_cast<std::int64_t>(*row_bytes)}), kName, "blocks"));

  switch (backend.device()) {
  case Device::kHost:
    host::dequantize_ggml(out, blocks, type);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::dequantize_ggml(static_cast<CudaBackend&>(backend), out, blocks, type);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return kernel_checks::unsupported(kName, backend);
}

} // namespace cookillm
