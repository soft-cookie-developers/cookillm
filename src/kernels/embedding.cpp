#include "kernels/embedding.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/host/embedding.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/embedding.hpp"
#endif

#include <cstdint>
#include <string>

namespace cookillm {

using kernel_checks::check_matrix;
using kernel_checks::check_shape;
using kernel_checks::invalid;

Status embed_int8(Backend& backend, const TensorView& out, const TensorView& ids,
                  const TensorView& table, const TensorView& scales, int group_size) {
  constexpr const char* kName = "embed_int8";
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, out, kName, "out", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, table, kName, "table", DType::kI32));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, scales, kName, "scales", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(require_device(backend, ids, "ids"));
  if (ids.dtype() != DType::kI32 || ids.rank() != 1 || !ids.is_contiguous()) {
    return invalid(kName, "ids must be a contiguous I32 vector");
  }
  if (group_size <= 0 || group_size % 4 != 0) {
    return invalid(kName,
                   "group_size " + std::to_string(group_size) + " is not a positive multiple of 4");
  }
  const std::int64_t tokens = ids.shape()[0];
  const std::int64_t vocab = table.shape()[0];
  const std::int64_t hidden = table.shape()[1] * 4;
  if (hidden % group_size != 0) {
    return invalid(kName, "hidden size " + std::to_string(hidden) +
                              " is not a multiple of group_size " + std::to_string(group_size));
  }
  COOKILLM_RETURN_IF_ERROR(
      check_shape(scales, Dims({vocab, hidden / group_size}), kName, "scales"));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, Dims({tokens, hidden}), kName, "out"));

  switch (backend.device()) {
  case Device::kHost:
    host::embed_int8(out, ids, table, scales, group_size);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::embed_int8(static_cast<CudaBackend&>(backend), out, ids, table, scales,
                            group_size);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return invalid(kName, "no implementation for " + std::string(device_name(backend.device())) +
                            " in this build");
}

Status embed_bf16_f32(Backend& backend, const TensorView& out, const TensorView& ids,
                      const TensorView& table) {
  constexpr const char* kName = "embed_bf16_f32";
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, out, kName, "out", DType::kF32));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, table, kName, "table", DType::kBF16));
  COOKILLM_RETURN_IF_ERROR(require_device(backend, ids, "ids"));
  if (ids.dtype() != DType::kI32 || ids.rank() != 1 || !ids.is_contiguous()) {
    return invalid(kName, "ids must be a contiguous I32 vector");
  }
  COOKILLM_RETURN_IF_ERROR(
      check_shape(out, Dims({ids.shape()[0], table.shape()[1]}), kName, "out"));
  switch (backend.device()) {
  case Device::kHost:
    host::embed_bf16_f32(out, ids, table);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::embed_bf16_f32(static_cast<CudaBackend&>(backend), out, ids, table);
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
