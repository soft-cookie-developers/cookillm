#include "kernels/ggml_matvec.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/dequant.hpp"
#include "kernels/host/ggml_matvec.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/ggml_matvec.hpp"
#endif

#include <cstdint>
#include <limits>
#include <optional>
#include <string>

namespace cookillm {
namespace {

using kernel_checks::check_matrix;
using kernel_checks::check_shape;
using kernel_checks::check_tensor;

constexpr std::int64_t kQ8_1Values = 32;
constexpr int kMaxCols = 8;

// The weight columns that `in_bytes` bytes of q8_1 per activation row hold, after checking that
// they are whole blocks of both q8_1 and `type`.
Result<std::int64_t> activation_cols(std::int64_t in_bytes, GgmlType type, const char* kernel) {
  const std::int64_t cols = in_bytes / kQ8_1BlockBytes * kQ8_1Values;
  if (in_bytes % kQ8_1BlockBytes != 0 || cols == 0 || cols % ggml_block_size(type) != 0) {
    return kernel_checks::invalid(kernel, "in rows of " + std::to_string(in_bytes) +
                                              " bytes are not whole q8_1 blocks covering whole " +
                                              std::string(ggml_type_name(type)) + " blocks");
  }
  return cols;
}

// The kernels index weight blocks with 32-bit integers.
Status check_block_count(std::int64_t blocks, const char* kernel) {
  if (blocks > std::numeric_limits<std::int32_t>::max()) {
    return kernel_checks::invalid(kernel, "weights of " + std::to_string(blocks) +
                                              " blocks, more than 32-bit indices reach");
  }
  return Status::ok();
}

} // namespace

bool ggml_matvec_supports(GgmlType type) {
  return dequantize_ggml_supports(type);
}

int ggml_matvec_max_cols(GgmlType type, std::int64_t cols) {
  // ggml_cuda_mmq_few_min_ncols in llama.cpp's mmq-few.cu, for compute capability 8.6.
  if (cols < 8 * 256) {
    return kMaxCols;
  }
  switch (type) {
  case GgmlType::kQ5_K:
    return 2;
  case GgmlType::kQ4_K:
  case GgmlType::kQ6_K:
    return 3;
  case GgmlType::kQ8_0:
  case GgmlType::kIQ3_S:
    return 4;
  case GgmlType::kIQ4_XS:
    return 5;
  default:
    return kMaxCols;
  }
}

int ggml_matvec_experts_max_tokens(GgmlType type) {
  // get_mmvq_mmid_max_batch_turing_plus in llama.cpp's mmvq.cu.
  switch (type) {
  case GgmlType::kIQ2_S:
  case GgmlType::kIQ3_XXS:
    return 7;
  case GgmlType::kIQ3_S:
    return 6;
  default:
    return kMaxCols;
  }
}

Status check_q8_1_output(const Backend& backend, const TensorView& q8, std::int64_t rows,
                         std::int64_t cols, const char* kernel, const char* name) {
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, q8, kernel, name, DType::kU8));
  if (cols % kQ8_1Values != 0) {
    return kernel_checks::invalid(kernel, std::string(name) + " holds rows of " +
                                              std::to_string(cols) +
                                              " values, not a multiple of 32");
  }
  return check_shape(q8, Dims({rows, cols / kQ8_1Values * kQ8_1BlockBytes}), kernel, name);
}

Status quantize_q8_1(Backend& backend, const TensorView& out, const TensorView& in) {
  constexpr const char* kName = "quantize_q8_1";
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, in, kName, "in", DType::kF32));
  COOKILLM_RETURN_IF_ERROR(
      check_q8_1_output(backend, out, in.shape()[0], in.shape()[1], kName, "out"));

  switch (backend.device()) {
  case Device::kHost:
    host::quantize_q8_1(out, in);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::quantize_q8_1(static_cast<CudaBackend&>(backend), out, in);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return kernel_checks::unsupported(kName, backend);
}

namespace {

// The checks of ggml_matvec, for weights of `type` that `in` multiplies into `out`.
Status check_plain(Backend& backend, const TensorView& out, const TensorView& weights,
                   GgmlType type, const TensorView& in, const char* kernel,
                   const char* weights_name) {
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, out, kernel, "out", DType::kF32));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, weights, kernel, weights_name, DType::kU8));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, in, kernel, "in", DType::kU8));
  if (!ggml_matvec_supports(type)) {
    return kernel_checks::invalid(kernel, std::string(ggml_type_name(type)) + " is not supported");
  }
  std::int64_t cols = 0;
  COOKILLM_ASSIGN_OR_RETURN(cols, activation_cols(in.shape()[1], type, kernel));
  const std::int64_t n = in.shape()[0];
  const std::int64_t rows = weights.shape()[0];
  const auto row_bytes = static_cast<std::int64_t>(*ggml_row_bytes(type, cols));
  COOKILLM_RETURN_IF_ERROR(check_shape(weights, Dims({rows, row_bytes}), kernel, weights_name));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, Dims({n, rows}), kernel, "out"));
  if (n > ggml_matvec_max_cols(type, cols)) {
    return kernel_checks::invalid(kernel, std::to_string(n) + " columns, more than the " +
                                              std::to_string(ggml_matvec_max_cols(type, cols)) +
                                              " taken for " + std::string(ggml_type_name(type)) +
                                              " rows of " + std::to_string(cols));
  }
  return check_block_count(rows * (cols / ggml_block_size(type)), kernel);
}

// The checks of ggml_matvec_experts.
Status check_experts(Backend& backend, const TensorView& out, const TensorView& weights,
                     GgmlType type, const TensorView& in, const TensorView& ids, const char* kernel,
                     const char* weights_name) {
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kernel, "out", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, weights, kernel, weights_name, DType::kU8, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, in, kernel, "in", DType::kU8, 3));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, ids, kernel, "ids", DType::kI32));
  if (!ggml_matvec_supports(type)) {
    return kernel_checks::invalid(kernel, std::string(ggml_type_name(type)) + " is not supported");
  }
  std::int64_t cols = 0;
  COOKILLM_ASSIGN_OR_RETURN(cols, activation_cols(in.shape()[2], type, kernel));
  const std::int64_t tokens = ids.shape()[0];
  const std::int64_t slots = ids.shape()[1];
  const std::int64_t n_in = in.shape()[1];
  const std::int64_t experts = weights.shape()[0];
  const std::int64_t rows = weights.shape()[1];
  const auto row_bytes = static_cast<std::int64_t>(*ggml_row_bytes(type, cols));
  COOKILLM_RETURN_IF_ERROR(
      check_shape(weights, Dims({experts, rows, row_bytes}), kernel, weights_name));
  COOKILLM_RETURN_IF_ERROR(check_shape(in, Dims({tokens, n_in, in.shape()[2]}), kernel, "in"));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, Dims({tokens, slots, rows}), kernel, "out"));
  if (n_in == 0 || slots % n_in != 0) {
    return kernel_checks::invalid(kernel, "in has " + std::to_string(n_in) +
                                              " rows per token, which does not divide " +
                                              std::to_string(slots) + " slots");
  }
  if (tokens > ggml_matvec_experts_max_tokens(type)) {
    return kernel_checks::invalid(kernel, std::to_string(tokens) + " tokens, more than the " +
                                              std::to_string(ggml_matvec_experts_max_tokens(type)) +
                                              " taken for " + std::string(ggml_type_name(type)));
  }
  return check_block_count(experts * rows * (cols / ggml_block_size(type)), kernel);
}

// The gate and up weights of a fused product share one shape.
Status check_same_shape(const TensorView& gate, const TensorView& up, const char* kernel) {
  return check_shape(up, gate.shape(), kernel, "up");
}

} // namespace

Status ggml_matvec(Backend& backend, const TensorView& out, const TensorView& weights,
                   GgmlType type, const TensorView& in) {
  constexpr const char* kName = "ggml_matvec";
  COOKILLM_RETURN_IF_ERROR(check_plain(backend, out, weights, type, in, kName, "weights"));
  switch (backend.device()) {
  case Device::kHost:
    host::ggml_matvec(out, weights, type, in);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::ggml_matvec(static_cast<CudaBackend&>(backend), out, weights, type, in);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return kernel_checks::unsupported(kName, backend);
}

Status ggml_matvec_glu(Backend& backend, const TensorView& out, const TensorView& gate,
                       const TensorView& up, GgmlType type, const TensorView& in) {
  constexpr const char* kName = "ggml_matvec_glu";
  COOKILLM_RETURN_IF_ERROR(check_plain(backend, out, gate, type, in, kName, "gate"));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, up, kName, "up", DType::kU8));
  COOKILLM_RETURN_IF_ERROR(check_same_shape(gate, up, kName));
  switch (backend.device()) {
  case Device::kHost:
    host::ggml_matvec_glu(out, gate, up, type, in);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::ggml_matvec_glu(static_cast<CudaBackend&>(backend), out, gate, up, type, in);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return kernel_checks::unsupported(kName, backend);
}

Status ggml_matvec_experts(Backend& backend, const TensorView& out, const TensorView& weights,
                           GgmlType type, const TensorView& in, const TensorView& ids) {
  constexpr const char* kName = "ggml_matvec_experts";
  COOKILLM_RETURN_IF_ERROR(check_experts(backend, out, weights, type, in, ids, kName, "weights"));
  switch (backend.device()) {
  case Device::kHost:
    host::ggml_matvec_experts(out, weights, type, in, ids);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::ggml_matvec_experts(static_cast<CudaBackend&>(backend), out, weights, type, in,
                                     ids);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return kernel_checks::unsupported(kName, backend);
}

Status ggml_matvec_experts_glu(Backend& backend, const TensorView& out, const TensorView& gate,
                               const TensorView& up, GgmlType type, const TensorView& in,
                               const TensorView& ids) {
  constexpr const char* kName = "ggml_matvec_experts_glu";
  COOKILLM_RETURN_IF_ERROR(check_experts(backend, out, gate, type, in, ids, kName, "gate"));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, up, kName, "up", DType::kU8, 3));
  COOKILLM_RETURN_IF_ERROR(check_same_shape(gate, up, kName));
  switch (backend.device()) {
  case Device::kHost:
    host::ggml_matvec_experts_glu(out, gate, up, type, in, ids);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::ggml_matvec_experts_glu(static_cast<CudaBackend&>(backend), out, gate, up, type,
                                         in, ids);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return kernel_checks::unsupported(kName, backend);
}

} // namespace cookillm
