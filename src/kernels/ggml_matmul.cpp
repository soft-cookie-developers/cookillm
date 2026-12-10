#include "kernels/ggml_matmul.hpp"

#include "cookillm/config.hpp"
#include "kernels/checks.hpp"
#include "kernels/ggml_matvec.hpp"
#include "kernels/host/ggml_matmul.hpp"

#if COOKILLM_WITH_CUDA
#include "core/cuda_backend.hpp"
#include "kernels/cuda/ggml_matmul.hpp"
#include "kernels/cuda/iq1_m_experts.hpp"
#endif

#include <cstdint>
#include <string>
#include <vector>

namespace cookillm {
namespace {

using kernel_checks::check_matrix;
using kernel_checks::check_rows;
using kernel_checks::check_shape;
using kernel_checks::check_tensor;
using kernel_checks::invalid;

// The products quantize whole units of 256 values, as llama.cpp's few-row MMQ reads them.
constexpr std::int64_t kUnitValues = 256;
// llama.cpp's MATRIX_ROW_PADDING: the values a weight row is read up to, at the end of a matrix.
constexpr std::int64_t kRowPadding = 512;
// Where the workspace of ggml_matmul_glu's separate products starts after the up product.
constexpr std::int64_t kWorkspaceAlign = 256;

std::int64_t aligned(std::int64_t bytes) {
  return (bytes + kWorkspaceAlign - 1) / kWorkspaceAlign * kWorkspaceAlign;
}

std::string type_name(GgmlType type) {
  return std::string(ggml_type_name(type));
}

// Ok when `type` is one the products run (`supported`) and `cols` values make whole units and
// whole blocks.
Status check_type(GgmlType type, bool supported, std::int64_t cols, const char* kernel) {
  if (!supported) {
    return invalid(kernel, type_name(type) + " is not supported");
  }
  if (cols <= 0 || cols % kUnitValues != 0 || cols % ggml_block_size(type) != 0) {
    return invalid(kernel, "rows of " + std::to_string(cols) + " values are not whole units of " +
                               std::to_string(kUnitValues));
  }
  return Status::ok();
}

// Ok when `weights` has `leading` dimensions before rows of `type` blocks covering `cols` values.
Status check_weights(const TensorView& weights, const Dims& leading, GgmlType type,
                     std::int64_t cols, const char* kernel, const char* name) {
  const auto row_bytes = static_cast<std::int64_t>(*ggml_row_bytes(type, cols));
  std::vector<std::int64_t> shape(leading.values().begin(), leading.values().end());
  shape.push_back(row_bytes);
  return check_shape(weights, Dims::from(shape).value(), kernel, name);
}

Status check_workspace(const Backend& backend, const TensorView& workspace, std::int64_t needed,
                       const char* kernel) {
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, workspace, kernel, "workspace", DType::kU8, 1));
  if (workspace.shape()[0] < needed) {
    return invalid(kernel, "workspace needs " + std::to_string(needed) + " bytes, has " +
                               std::to_string(workspace.shape()[0]));
  }
  return Status::ok();
}

// The checks of ggml_matmul and ggml_matmul_glu. `out_rows_apart` allows the rows of out to be
// spaced apart.
Status check_dense(const Backend& backend, const TensorView& out, const TensorView& weights,
                   GgmlType type, const TensorView& in, const TensorView& workspace,
                   std::int64_t workspace_bytes, bool out_rows_apart, const char* kernel,
                   const char* weights_name) {
  COOKILLM_RETURN_IF_ERROR(out_rows_apart ? check_rows(backend, out, kernel, "out", DType::kF32)
                                          : check_matrix(backend, out, kernel, "out", DType::kF32));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, weights, kernel, weights_name, DType::kU8));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, in, kernel, "in", DType::kF32));
  const std::int64_t n = in.shape()[0];
  const std::int64_t cols = in.shape()[1];
  const std::int64_t rows = weights.shape()[0];
  COOKILLM_RETURN_IF_ERROR(check_type(type, ggml_matmul_supports(type), cols, kernel));
  COOKILLM_RETURN_IF_ERROR(check_weights(weights, Dims({rows}), type, cols, kernel, weights_name));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, Dims({n, rows}), kernel, "out"));
  if (n <= ggml_matvec_max_cols(type, cols)) {
    return invalid(kernel, std::to_string(n) +
                               " rows of activations, which ggml_matvec takes for " +
                               type_name(type) + " rows of " + std::to_string(cols));
  }
  return check_workspace(backend, workspace, workspace_bytes, kernel);
}

// The checks of ggml_matmul_experts and ggml_matmul_experts_glu.
Status check_experts(const Backend& backend, const TensorView& out, const TensorView& weights,
                     GgmlType type, const TensorView& in, const TensorView& ids,
                     const TensorView& workspace, std::int64_t workspace_bytes, const char* kernel,
                     const char* weights_name) {
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, out, kernel, "out", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, weights, kernel, weights_name, DType::kU8, 3));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, in, kernel, "in", DType::kF32, 3));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, ids, kernel, "ids", DType::kI32));
  const std::int64_t tokens = ids.shape()[0];
  const std::int64_t slots = ids.shape()[1];
  const std::int64_t n_in = in.shape()[1];
  const std::int64_t cols = in.shape()[2];
  const std::int64_t experts = weights.shape()[0];
  const std::int64_t rows = weights.shape()[1];
  COOKILLM_RETURN_IF_ERROR(check_type(type, ggml_matmul_experts_supports(type), cols, kernel));
  COOKILLM_RETURN_IF_ERROR(
      check_weights(weights, Dims({experts, rows}), type, cols, kernel, weights_name));
  COOKILLM_RETURN_IF_ERROR(check_shape(in, Dims({tokens, n_in, cols}), kernel, "in"));
  COOKILLM_RETURN_IF_ERROR(check_shape(out, Dims({tokens, slots, rows}), kernel, "out"));
  if (n_in != 1 && n_in != slots) {
    return invalid(kernel, "in has " + std::to_string(n_in) +
                               " rows per token, neither 1 nor the " + std::to_string(slots) +
                               " slots");
  }
  if (tokens <= ggml_matvec_experts_max_tokens(type)) {
    return invalid(kernel, std::to_string(tokens) +
                               " tokens, which ggml_matvec_experts takes for " + type_name(type));
  }
  return check_workspace(backend, workspace, workspace_bytes, kernel);
}

#if COOKILLM_WITH_CUDA

// The first `bytes` of the workspace as F32 `shape`, and the rest of it after them.
struct Split {
  TensorView values;
  TensorView rest;
};

Result<Split> split_workspace(const TensorView& workspace, const Dims& shape) {
  const std::int64_t bytes = aligned(shape.product() * static_cast<std::int64_t>(sizeof(float)));
  Split split;
  COOKILLM_ASSIGN_OR_RETURN(split.values, TensorView::contiguous(workspace.data(), DType::kF32,
                                                                 shape, workspace.device()));
  COOKILLM_ASSIGN_OR_RETURN(split.rest, workspace.narrow(0, bytes, workspace.shape()[0] - bytes));
  return split;
}

#endif

} // namespace

bool ggml_matmul_supports(GgmlType type) {
  return ggml_matvec_supports(type) && type != GgmlType::kIQ1_M;
}

bool ggml_matmul_experts_supports(GgmlType type) {
  return ggml_matvec_supports(type);
}

std::int64_t ggml_matmul_padding_bytes(GgmlType type, std::int64_t cols) {
  const std::int64_t missing = (kRowPadding - cols % kRowPadding) % kRowPadding;
  return missing == 0 ? 0 : static_cast<std::int64_t>(*ggml_row_bytes(type, missing));
}

std::int64_t ggml_matmul_workspace_bytes(const Backend& backend, GgmlType type, std::int64_t n,
                                         std::int64_t rows, std::int64_t cols) {
#if COOKILLM_WITH_CUDA
  if (backend.device() == Device::kCuda) {
    return cuda::ggml_matmul_workspace_bytes(static_cast<const CudaBackend&>(backend), type, n,
                                             rows, cols);
  }
#endif
  (void)backend;
  (void)type;
  (void)n;
  (void)rows;
  (void)cols;
  return 0;
}

std::int64_t ggml_matmul_glu_workspace_bytes(const Backend& backend, GgmlType type, std::int64_t n,
                                             std::int64_t rows, std::int64_t cols) {
  if (backend.device() == Device::kHost) {
    return 0;
  }
  return aligned(n * rows * static_cast<std::int64_t>(sizeof(float))) +
         ggml_matmul_workspace_bytes(backend, type, n, rows, cols);
}

std::int64_t ggml_matmul_experts_workspace_bytes(const Backend& backend, GgmlType type,
                                                 std::int64_t tokens, std::int64_t slots,
                                                 std::int64_t experts, std::int64_t rows,
                                                 std::int64_t cols) {
#if COOKILLM_WITH_CUDA
  if (backend.device() == Device::kCuda && type == GgmlType::kIQ1_M) {
    return cuda::iq1_m_experts_workspace_bytes(tokens, slots, experts);
  }
  if (backend.device() == Device::kCuda) {
    return cuda::ggml_matmul_experts_workspace_bytes(static_cast<const CudaBackend&>(backend), type,
                                                     tokens, slots, experts, rows, cols);
  }
#endif
  (void)backend;
  (void)type;
  (void)tokens;
  (void)slots;
  (void)experts;
  (void)rows;
  (void)cols;
  return 0;
}

std::int64_t ggml_matmul_experts_glu_workspace_bytes(const Backend& backend, GgmlType type,
                                                     std::int64_t tokens, std::int64_t slots,
                                                     std::int64_t experts, std::int64_t rows,
                                                     std::int64_t cols) {
  if (backend.device() == Device::kHost) {
    return 0;
  }
  if (type == GgmlType::kIQ1_M) {
    // One kernel takes both products.
    return ggml_matmul_experts_workspace_bytes(backend, type, tokens, slots, experts, rows, cols);
  }
  return aligned(tokens * slots * rows * static_cast<std::int64_t>(sizeof(float))) +
         ggml_matmul_experts_workspace_bytes(backend, type, tokens, slots, experts, rows, cols);
}

Status ggml_matmul(Backend& backend, const TensorView& out, const TensorView& weights,
                   GgmlType type, const TensorView& in, const TensorView& workspace) {
  constexpr const char* kName = "ggml_matmul";
  if (in.rank() != 2 || weights.rank() != 2) {
    return invalid(kName, "in and weights must be matrices");
  }
  COOKILLM_RETURN_IF_ERROR(check_dense(
      backend, out, weights, type, in, workspace,
      ggml_matmul_workspace_bytes(backend, type, in.shape()[0], weights.shape()[0], in.shape()[1]),
      true, kName, "weights"));
  switch (backend.device()) {
  case Device::kHost:
    host::ggml_matmul(out, weights, type, in);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    return cuda::ggml_matmul(static_cast<CudaBackend&>(backend), out, weights, type, in, workspace);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return kernel_checks::unsupported(kName, backend);
}

Status ggml_matmul_glu(Backend& backend, const TensorView& out, const TensorView& gate,
                       const TensorView& up, GgmlType type, const TensorView& in,
                       const TensorView& workspace) {
  constexpr const char* kName = "ggml_matmul_glu";
  if (in.rank() != 2 || gate.rank() != 2) {
    return invalid(kName, "in and gate must be matrices");
  }
  const std::int64_t n = in.shape()[0];
  const std::int64_t rows = gate.shape()[0];
  const std::int64_t cols = in.shape()[1];
  COOKILLM_RETURN_IF_ERROR(check_dense(
      backend, out, gate, type, in, workspace,
      ggml_matmul_glu_workspace_bytes(backend, type, n, rows, cols), false, kName, "gate"));
  COOKILLM_RETURN_IF_ERROR(check_matrix(backend, up, kName, "up", DType::kU8));
  COOKILLM_RETURN_IF_ERROR(check_shape(up, gate.shape(), kName, "up"));
  switch (backend.device()) {
  case Device::kHost:
    host::ggml_matmul_glu(out, gate, up, type, in);
    return Status::ok();
  case Device::kCuda: {
#if COOKILLM_WITH_CUDA
    auto& cuda = static_cast<CudaBackend&>(backend);
    if (cuda::ggml_matmul_fuses_glu(gate, type, in)) {
      return cuda::ggml_matmul_glu(cuda, out, gate, up, type, in, workspace);
    }
    Split split;
    COOKILLM_ASSIGN_OR_RETURN(split, split_workspace(workspace, out.shape()));
    COOKILLM_RETURN_IF_ERROR(cuda::ggml_matmul(cuda, out, gate, type, in, split.rest));
    COOKILLM_RETURN_IF_ERROR(cuda::ggml_matmul(cuda, split.values, up, type, in, split.rest));
    return cuda::ggml_swiglu(cuda, out, out, split.values);
#else
    break;
#endif
  }
  case Device::kMetal:
    break;
  }
  return kernel_checks::unsupported(kName, backend);
}

Status ggml_matmul_experts(Backend& backend, const TensorView& out, const TensorView& weights,
                           GgmlType type, const TensorView& in, const TensorView& ids,
                           const TensorView& workspace) {
  constexpr const char* kName = "ggml_matmul_experts";
  if (in.rank() != 3 || weights.rank() != 3 || ids.rank() != 2) {
    return invalid(kName, "in and weights must have rank 3, ids rank 2");
  }
  COOKILLM_RETURN_IF_ERROR(check_experts(
      backend, out, weights, type, in, ids, workspace,
      ggml_matmul_experts_workspace_bytes(backend, type, ids.shape()[0], ids.shape()[1],
                                          weights.shape()[0], weights.shape()[1], in.shape()[2]),
      kName, "weights"));
  switch (backend.device()) {
  case Device::kHost:
    host::ggml_matmul_experts(out, weights, type, in, ids);
    return Status::ok();
  case Device::kCuda:
#if COOKILLM_WITH_CUDA
    if (type == GgmlType::kIQ1_M) {
      return cuda::iq1_m_experts(static_cast<CudaBackend&>(backend), out, weights, in, ids,
                                 workspace);
    }
    return cuda::ggml_matmul_experts(static_cast<CudaBackend&>(backend), out, weights, type, in,
                                     ids, workspace);
#else
    break;
#endif
  case Device::kMetal:
    break;
  }
  return kernel_checks::unsupported(kName, backend);
}

Status ggml_matmul_experts_glu(Backend& backend, const TensorView& out, const TensorView& gate,
                               const TensorView& up, GgmlType type, const TensorView& in,
                               const TensorView& ids, const TensorView& workspace) {
  constexpr const char* kName = "ggml_matmul_experts_glu";
  if (in.rank() != 3 || gate.rank() != 3 || ids.rank() != 2) {
    return invalid(kName, "in and gate must have rank 3, ids rank 2");
  }
  COOKILLM_RETURN_IF_ERROR(check_experts(
      backend, out, gate, type, in, ids, workspace,
      ggml_matmul_experts_glu_workspace_bytes(backend, type, ids.shape()[0], ids.shape()[1],
                                              gate.shape()[0], gate.shape()[1], in.shape()[2]),
      kName, "gate"));
  COOKILLM_RETURN_IF_ERROR(check_tensor(backend, up, kName, "up", DType::kU8, 3));
  COOKILLM_RETURN_IF_ERROR(check_shape(up, gate.shape(), kName, "up"));
  switch (backend.device()) {
  case Device::kHost:
    host::ggml_matmul_experts_glu(out, gate, up, type, in, ids);
    return Status::ok();
  case Device::kCuda: {
#if COOKILLM_WITH_CUDA
    auto& cuda = static_cast<CudaBackend&>(backend);
    if (type == GgmlType::kIQ1_M) {
      return cuda::iq1_m_experts_glu(cuda, out, gate, up, in, ids, workspace);
    }
    if (cuda::ggml_matmul_experts_fuses_glu(gate, type, in, ids)) {
      return cuda::ggml_matmul_experts_glu(cuda, out, gate, up, type, in, ids, workspace);
    }
    Split split;
    COOKILLM_ASSIGN_OR_RETURN(split, split_workspace(workspace, out.shape()));
    COOKILLM_RETURN_IF_ERROR(cuda::ggml_matmul_experts(cuda, out, gate, type, in, ids, split.rest));
    COOKILLM_RETURN_IF_ERROR(
        cuda::ggml_matmul_experts(cuda, split.values, up, type, in, ids, split.rest));
    return cuda::ggml_swiglu(cuda, out, out, split.values);
#else
    break;
#endif
  }
  case Device::kMetal:
    break;
  }
  return kernel_checks::unsupported(kName, backend);
}

} // namespace cookillm
