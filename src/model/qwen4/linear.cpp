#include "model/qwen4/linear.hpp"

#include "core/half.hpp"
#include "kernels/f32_activation.hpp"
#include "kernels/f32_linear.hpp"
#include "kernels/f32_matmul.hpp"
#include "kernels/ggml_matmul.hpp"
#include "kernels/ggml_matvec.hpp"
#include "model/qwen4/state.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <span>
#include <vector>

namespace cookillm::qwen4 {
namespace {

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "qwen4 weights: " + what);
}

Result<GgufCheckpointTensor> find(const GgufCheckpoint& checkpoint, const std::string& name) {
  const GgufCheckpointTensor tensor = checkpoint.find(name);
  if (tensor.info == nullptr) {
    return Status(StatusCode::kNotFound, "qwen4 weights: checkpoint has no tensor " + name);
  }
  return tensor;
}

// Copies `bytes` into memory from `arena`, followed by `padding` zero bytes.
Result<void*> upload(Backend& backend, DeviceArena& arena, std::span<const std::byte> bytes,
                     std::int64_t padding = 0) {
  void* destination = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(destination,
                            arena.allocate(bytes.size() + static_cast<std::size_t>(padding)));
  COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(destination, bytes.data(), bytes.size()));
  COOKILLM_RETURN_IF_ERROR(backend.fill_zero(static_cast<std::byte*>(destination) + bytes.size(),
                                             static_cast<std::size_t>(padding)));
  return destination;
}

std::string dims_string(const std::vector<std::uint64_t>& dims) {
  std::string s = "[";
  for (std::size_t i = 0; i < dims.size(); ++i) {
    s += (i ? "," : "") + std::to_string(dims[i]);
  }
  return s + "]";
}

} // namespace

std::int64_t padding_bytes(GgmlType type, std::int64_t cols) {
  return type == GgmlType::kBF16 || type == GgmlType::kF32 ? 0
                                                           : ggml_matmul_padding_bytes(type, cols);
}

Result<Matrix> load_matrix(Backend& backend, DeviceArena& arena, const GgufCheckpoint& checkpoint,
                           const std::string& name, std::int64_t rows, std::int64_t cols) {
  GgufCheckpointTensor tensor;
  COOKILLM_ASSIGN_OR_RETURN(tensor, find(checkpoint, name));
  const GgufTensorInfo& info = *tensor.info;
  Matrix m;
  m.type = info.type;
  m.cols = static_cast<std::int64_t>(info.dims.at(0));
  m.rows = info.dims.size() > 1 ? static_cast<std::int64_t>(info.dims[1]) : 1;
  if (info.dims.size() > 2 || (rows >= 0 && m.rows != rows) || m.cols != cols) {
    return invalid(name + " has shape " + dims_string(info.dims) + ", expected [" +
                   std::to_string(cols) + "," + std::to_string(rows) + "]");
  }
  if (m.quantized() && !ggml_matvec_supports(m.type)) {
    return invalid(name + " is " + std::string(ggml_type_name(m.type)) +
                   ", which the products do not run");
  }
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(
      data, upload(backend, arena, tensor.shard->data(info), padding_bytes(m.type, m.cols)));
  if (m.quantized()) {
    const auto row_bytes = static_cast<std::int64_t>(info.nbytes) / m.rows;
    COOKILLM_ASSIGN_OR_RETURN(
        m.data,
        TensorView::contiguous(data, DType::kU8, Dims({m.rows, row_bytes}), backend.device()));
  } else {
    const DType dtype = m.type == GgmlType::kBF16 ? DType::kBF16 : DType::kF32;
    COOKILLM_ASSIGN_OR_RETURN(
        m.data, TensorView::contiguous(data, dtype, Dims({m.rows, m.cols}), backend.device()));
  }
  return m;
}

Result<Matrix> load_stacked(Backend& backend, DeviceArena& arena, const GgufCheckpoint& checkpoint,
                            std::span<const StackedPart> parts, std::int64_t cols) {
  if (parts.empty()) {
    return invalid("a stack needs at least one tensor");
  }
  std::vector<GgufCheckpointTensor> tensors;
  Matrix m;
  m.cols = cols;
  for (const StackedPart& part : parts) {
    GgufCheckpointTensor tensor;
    COOKILLM_ASSIGN_OR_RETURN(tensor, find(checkpoint, part.name));
    const GgufTensorInfo& info = *tensor.info;
    if (info.dims != std::vector<std::uint64_t>{static_cast<std::uint64_t>(cols),
                                                static_cast<std::uint64_t>(part.rows)}) {
      return invalid(part.name + " has shape " + dims_string(info.dims) + ", expected [" +
                     std::to_string(cols) + "," + std::to_string(part.rows) + "]");
    }
    if (!tensors.empty() && info.type != m.type) {
      return invalid(part.name + " is " + std::string(ggml_type_name(info.type)) + ", but " +
                     parts.front().name + " is " + std::string(ggml_type_name(m.type)) +
                     ": a stack shares one type");
    }
    m.type = info.type;
    m.rows += part.rows;
    m.part_rows.push_back(part.rows);
    tensors.push_back(tensor);
  }
  if (m.quantized() && !ggml_matvec_supports(m.type)) {
    return invalid(parts.front().name + " is " + std::string(ggml_type_name(m.type)) +
                   ", which the products do not run");
  }
  std::size_t total = 0;
  for (const GgufCheckpointTensor& tensor : tensors) {
    total += tensor.info->nbytes;
  }
  // Zeros after the last part only: what the kernels read past the end of an earlier part is the
  // next part's first row, which they multiply by zero activations as they do the zeros, so each
  // part's products equal those of the tensor on its own.
  const std::int64_t padding = padding_bytes(m.type, cols);
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(data, arena.allocate(total + static_cast<std::size_t>(padding)));
  COOKILLM_RETURN_IF_ERROR(
      backend.fill_zero(static_cast<std::byte*>(data) + total, static_cast<std::size_t>(padding)));
  std::size_t offset = 0;
  for (const GgufCheckpointTensor& tensor : tensors) {
    const std::span<const std::byte> bytes = tensor.shard->data(*tensor.info);
    COOKILLM_RETURN_IF_ERROR(
        backend.copy_to_device(static_cast<std::byte*>(data) + offset, bytes.data(), bytes.size()));
    offset += bytes.size();
  }
  if (m.quantized()) {
    const auto row_bytes = static_cast<std::int64_t>(total) / m.rows;
    COOKILLM_ASSIGN_OR_RETURN(
        m.data,
        TensorView::contiguous(data, DType::kU8, Dims({m.rows, row_bytes}), backend.device()));
  } else {
    const DType dtype = m.type == GgmlType::kBF16 ? DType::kBF16 : DType::kF32;
    COOKILLM_ASSIGN_OR_RETURN(
        m.data, TensorView::contiguous(data, dtype, Dims({m.rows, m.cols}), backend.device()));
  }
  return m;
}

Result<ExpertMatrices> load_experts(Backend& backend, DeviceArena& arena,
                                    const GgufCheckpoint& checkpoint, const std::string& name,
                                    std::int64_t experts, std::int64_t rows, std::int64_t cols) {
  GgufCheckpointTensor tensor;
  COOKILLM_ASSIGN_OR_RETURN(tensor, find(checkpoint, name));
  const GgufTensorInfo& info = *tensor.info;
  if (info.dims != std::vector<std::uint64_t>{static_cast<std::uint64_t>(cols),
                                              static_cast<std::uint64_t>(rows),
                                              static_cast<std::uint64_t>(experts)}) {
    return invalid(name + " has shape " + dims_string(info.dims));
  }
  if (!ggml_matvec_supports(info.type)) {
    return invalid(name + " is " + std::string(ggml_type_name(info.type)) +
                   ", which the expert products do not run");
  }
  ExpertMatrices e;
  e.type = info.type;
  e.experts = experts;
  e.rows = rows;
  e.cols = cols;
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(
      data, upload(backend, arena, tensor.shard->data(info), padding_bytes(info.type, cols)));
  const auto row_bytes = static_cast<std::int64_t>(info.nbytes) / (experts * rows);
  COOKILLM_ASSIGN_OR_RETURN(
      e.data,
      TensorView::contiguous(data, DType::kU8, Dims({experts, rows, row_bytes}), backend.device()));
  return e;
}

Result<TensorView> load_f32(Backend& backend, DeviceArena& arena, const GgufCheckpoint& checkpoint,
                            const std::string& name, const Dims& shape) {
  GgufCheckpointTensor tensor;
  COOKILLM_ASSIGN_OR_RETURN(tensor, find(checkpoint, name));
  const GgufTensorInfo& info = *tensor.info;
  if (static_cast<std::int64_t>(info.elements()) != shape.product()) {
    return invalid(name + " has shape " + dims_string(info.dims) + ", expected " +
                   std::to_string(shape.product()) + " values");
  }
  const std::span<const std::byte> bytes = tensor.shard->data(info);
  void* data = nullptr;
  if (info.type == GgmlType::kF32) {
    COOKILLM_ASSIGN_OR_RETURN(data, upload(backend, arena, bytes));
  } else if (info.type == GgmlType::kBF16) {
    std::vector<float> widened(static_cast<std::size_t>(shape.product()));
    for (std::size_t i = 0; i < widened.size(); ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, bytes.data() + 2 * i, 2);
      widened[i] = bf16_bits_to_float(bits);
    }
    COOKILLM_ASSIGN_OR_RETURN(
        data, upload(backend, arena, std::as_bytes(std::span<const float>(widened))));
    // The copy reads `widened` until the backend is done with it.
    COOKILLM_RETURN_IF_ERROR(backend.synchronize());
  } else {
    return invalid(name + " is " + std::string(ggml_type_name(info.type)) +
                   ", expected F32 or BF16");
  }
  return TensorView::contiguous(data, DType::kF32, shape, backend.device());
}

Result<TensorView> allocate(Backend& backend, DeviceArena& arena, DType dtype, const Dims& shape) {
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(
      data, arena.allocate(static_cast<std::size_t>(shape.product()) * dtype_size(dtype)));
  return TensorView::contiguous(data, dtype, shape, backend.device());
}

Result<TensorView> allocate_q8(Backend& backend, DeviceArena& scratch, std::int64_t n,
                               std::int64_t cols) {
  return allocate(backend, scratch, DType::kU8, Dims({n, cols / 32 * kQ8_1BlockBytes}));
}

Result<TensorView> quantize(Backend& backend, DeviceArena& scratch, const TensorView& in) {
  TensorView q8;
  COOKILLM_ASSIGN_OR_RETURN(q8, allocate_q8(backend, scratch, in.shape()[0], in.shape()[1]));
  COOKILLM_RETURN_IF_ERROR(quantize_q8_1(backend, q8, in));
  return q8;
}

namespace {

// The matrix-vector products take a few rows at a time, as many as a decode step has. Where a
// product of more rows has no matrix kernel, it is multiplied `most` rows at a time:
// product(views) gets the rows [at, at + count) of each of `views`.
template <std::size_t N, typename Product>
Status by_rows(std::int64_t n, std::int64_t most, const std::array<TensorView, N>& views,
               Product&& product) {
  for (std::int64_t at = 0; at < n; at += most) {
    const std::int64_t count = std::min(most, n - at);
    std::array<TensorView, N> rows;
    for (std::size_t i = 0; i < N; ++i) {
      COOKILLM_ASSIGN_OR_RETURN(rows[i], views[i].narrow(0, at, count));
    }
    COOKILLM_RETURN_IF_ERROR(product(rows));
  }
  return Status::ok();
}

using Two = std::array<TensorView, 2>;
using Three = std::array<TensorView, 3>;

// Runs `work` and then releases what it allocated from `scratch`. Work on the backend runs in
// order: the next user of that memory runs after it.
template <typename Work> Status with_scratch(DeviceArena& scratch, Work&& work) {
  const DeviceArena::Mark before = scratch.mark();
  const Status status = work();
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

Result<TensorView> workspace(Backend& backend, DeviceArena& scratch, std::int64_t bytes) {
  return allocate(backend, scratch, DType::kU8, Dims({std::max<std::int64_t>(bytes, 1)}));
}

// product(weights, out) for each part of the matrix: its rows of the weights and its block of the
// columns of `out`.
template <typename Product>
Status by_parts(const Matrix& matrix, const TensorView& out, Product&& product) {
  if (matrix.part_rows.empty()) {
    return product(matrix.data, out);
  }
  std::int64_t first = 0;
  for (const std::int64_t rows : matrix.part_rows) {
    TensorView weights;
    COOKILLM_ASSIGN_OR_RETURN(weights, matrix.data.narrow(0, first, rows));
    TensorView part_out;
    COOKILLM_ASSIGN_OR_RETURN(part_out, out.narrow(1, first, rows));
    COOKILLM_RETURN_IF_ERROR(product(weights, part_out));
    first += rows;
  }
  return Status::ok();
}

std::int64_t largest_part(const Matrix& matrix) {
  return matrix.part_rows.empty()
             ? matrix.rows
             : *std::max_element(matrix.part_rows.begin(), matrix.part_rows.end());
}

// Whether n activation rows times a quantized matrix run through a matrix kernel: more than the
// matrix-vector kernel takes, of a type with a matrix kernel (none for a dense IQ1_M matrix, which
// llama.cpp hands to cuBLAS; the model has none).
bool matrix_kernel(GgmlType type, std::int64_t cols, std::int64_t n) {
  return n > ggml_matvec_max_cols(type, cols) && ggml_matmul_supports(type);
}

bool experts_matrix_kernel(GgmlType type, std::int64_t tokens) {
  return tokens > ggml_matvec_experts_max_tokens(type) && ggml_matmul_experts_supports(type);
}

// Whether n activation rows times a BF16 or F32 matrix run through f32_matmul. llama.cpp
// multiplies a one-row matrix with its matrix-vector kernel at any n, so that stays on f32_linear.
bool f32_matrix_kernel(const Matrix& matrix, std::int64_t n) {
  return n > kF32LinearMaxCols && matrix.rows > 1;
}

// Whether gate and up run as one product (fused, or as one kernel launch of the matrix-vector
// kernel): two quantized matrices of one type, neither of them a stack.
bool fused_pair(const Matrix& gate, const Matrix& up) {
  return gate.quantized() && up.type == gate.type && gate.part_rows.empty() && up.part_rows.empty();
}

Status matvec(Backend& backend, const TensorView& out, const Matrix& matrix, const TensorView& q8) {
  return by_rows(out.shape()[0], ggml_matvec_max_cols(matrix.type, matrix.cols), Two{out, q8},
                 [&](const Two& rows) {
                   return ggml_matvec(backend, rows[0], matrix.data, matrix.type, rows[1]);
                 });
}

// `q8` when given, otherwise quantize(in) from `scratch`. `in` may have leading dimensions before
// its rows of values, which the result keeps.
Result<TensorView> activations_q8(Backend& backend, DeviceArena& scratch, const TensorView& in,
                                  const TensorView& q8) {
  if (q8.rank() != 0) {
    return q8;
  }
  const std::int64_t cols = in.shape()[in.rank() - 1];
  TensorView flat;
  COOKILLM_ASSIGN_OR_RETURN(flat, TensorView::contiguous(in.data(), DType::kF32,
                                                         Dims({in.numel() / cols, cols}),
                                                         backend.device()));
  TensorView made;
  COOKILLM_ASSIGN_OR_RETURN(made, quantize(backend, scratch, flat));
  if (in.rank() == 2) {
    return made;
  }
  return TensorView::contiguous(made.data(), DType::kU8,
                                Dims({in.shape()[0], in.shape()[1], made.shape()[1]}),
                                backend.device());
}

} // namespace

std::int64_t linear_workspace_bytes(const Backend& backend, const Matrix& matrix, std::int64_t n) {
  if (!matrix.quantized()) {
    return f32_matrix_kernel(matrix, n)
               ? f32_matmul_workspace_bytes(backend, matrix.data.dtype(), n, matrix.cols)
               : 0;
  }
  return matrix_kernel(matrix.type, matrix.cols, n)
             ? ggml_matmul_workspace_bytes(backend, matrix.type, n, largest_part(matrix),
                                           matrix.cols)
             : 0;
}

std::int64_t expert_linear_workspace_bytes(const Backend& backend, const ExpertMatrices& experts,
                                           std::int64_t n, std::int64_t slots) {
  return experts_matrix_kernel(experts.type, n)
             ? ggml_matmul_experts_workspace_bytes(backend, experts.type, n, slots, experts.experts,
                                                   experts.rows, experts.cols)
             : 0;
}

std::int64_t swiglu_linear_workspace_bytes(const Backend& backend, const Matrix& gate,
                                           const Matrix& up, std::int64_t n) {
  if (fused_pair(gate, up)) {
    return matrix_kernel(gate.type, gate.cols, n)
               ? ggml_matmul_glu_workspace_bytes(backend, gate.type, n, gate.rows, gate.cols)
               : 0;
  }
  return std::max(linear_workspace_bytes(backend, gate, n), linear_workspace_bytes(backend, up, n));
}

std::int64_t expert_swiglu_linear_workspace_bytes(const Backend& backend,
                                                  const ExpertMatrices& gate,
                                                  const ExpertMatrices& up, std::int64_t n,
                                                  std::int64_t slots) {
  if (gate.type == up.type) {
    return experts_matrix_kernel(gate.type, n)
               ? ggml_matmul_experts_glu_workspace_bytes(backend, gate.type, n, slots, gate.experts,
                                                         gate.rows, gate.cols)
               : 0;
  }
  return std::max(expert_linear_workspace_bytes(backend, gate, n, slots),
                  expert_linear_workspace_bytes(backend, up, n, slots));
}

std::size_t aligned_q8_bytes(std::int64_t n, std::int64_t cols) {
  return aligned_bytes(DType::kU8, Dims({n, cols / 32 * kQ8_1BlockBytes}));
}

namespace {

// What workspace() takes for `bytes`.
std::size_t workspace_scratch_bytes(std::int64_t bytes) {
  return aligned_bytes(DType::kU8, Dims({std::max<std::int64_t>(bytes, 1)}));
}

} // namespace

std::size_t linear_scratch_bytes(const Backend& backend, const Matrix& matrix, std::int64_t n,
                                 bool has_q8) {
  if (!matrix.quantized()) {
    return f32_matrix_kernel(matrix, n)
               ? workspace_scratch_bytes(linear_workspace_bytes(backend, matrix, n))
               : 0;
  }
  if (matrix_kernel(matrix.type, matrix.cols, n)) {
    return workspace_scratch_bytes(linear_workspace_bytes(backend, matrix, n));
  }
  return has_q8 ? 0 : aligned_q8_bytes(n, matrix.cols);
}

std::size_t expert_linear_scratch_bytes(const Backend& backend, const ExpertMatrices& experts,
                                        std::int64_t n, std::int64_t slots, std::int64_t in_rows,
                                        bool has_q8) {
  if (experts_matrix_kernel(experts.type, n)) {
    return workspace_scratch_bytes(expert_linear_workspace_bytes(backend, experts, n, slots));
  }
  return has_q8 ? 0 : aligned_q8_bytes(n * in_rows, experts.cols);
}

std::size_t swiglu_linear_scratch_bytes(const Backend& backend, const Matrix& gate,
                                        const Matrix& up, std::int64_t n, bool has_q8) {
  if (fused_pair(gate, up)) {
    if (matrix_kernel(gate.type, gate.cols, n)) {
      return workspace_scratch_bytes(swiglu_linear_workspace_bytes(backend, gate, up, n));
    }
    return has_q8 ? 0 : aligned_q8_bytes(n, gate.cols);
  }
  return aligned_f32_bytes(Dims({n, gate.rows})) +
         std::max(linear_scratch_bytes(backend, gate, n, has_q8),
                  linear_scratch_bytes(backend, up, n, has_q8));
}

std::size_t expert_swiglu_linear_scratch_bytes(const Backend& backend, const ExpertMatrices& gate,
                                               const ExpertMatrices& up, std::int64_t n,
                                               std::int64_t slots, std::int64_t in_rows,
                                               bool has_q8) {
  if (up.type == gate.type) {
    if (experts_matrix_kernel(gate.type, n)) {
      return workspace_scratch_bytes(
          expert_swiglu_linear_workspace_bytes(backend, gate, up, n, slots));
    }
    return has_q8 ? 0 : aligned_q8_bytes(n * in_rows, gate.cols);
  }
  return aligned_f32_bytes(Dims({n, slots, gate.rows})) +
         std::max(expert_linear_scratch_bytes(backend, gate, n, slots, in_rows, has_q8),
                  expert_linear_scratch_bytes(backend, up, n, slots, in_rows, has_q8));
}

Status linear(Backend& backend, DeviceArena& scratch, const TensorView& out, const TensorView& in,
              const Matrix& matrix, const TensorView& q8) {
  const std::int64_t n = out.shape()[0];
  if (!matrix.quantized()) {
    if (f32_matrix_kernel(matrix, n)) {
      return with_scratch(scratch, [&]() -> Status {
        TensorView work;
        COOKILLM_ASSIGN_OR_RETURN(
            work, workspace(backend, scratch, linear_workspace_bytes(backend, matrix, n)));
        return by_parts(matrix, out, [&](const TensorView& weights, const TensorView& part_out) {
          return f32_matmul(backend, part_out, in, weights, work);
        });
      });
    }
    if (matrix.rows == 1 && n > kF32LinearMaxCols && out.is_contiguous()) {
      // One weight row times many activation rows, as llama.cpp runs it: the activations as the
      // matrix and the row as the one activation vector, giving out ([n, 1], the same memory as
      // [1, n]) in one launch.
      TensorView out_row;
      COOKILLM_ASSIGN_OR_RETURN(
          out_row, TensorView::contiguous(out.data(), DType::kF32, Dims({1, n}), backend.device()));
      if (matrix.data.dtype() != DType::kF32) {
        return Status(StatusCode::kInvalidArgument,
                      "qwen4 linear: a one-row matrix multiplies many rows only as F32");
      }
      return f32_linear(backend, out_row, matrix.data, in);
    }
    return by_rows(n, kF32LinearMaxCols, Two{out, in}, [&](const Two& rows) {
      return f32_linear(backend, rows[0], rows[1], matrix.data);
    });
  }
  return with_scratch(scratch, [&]() -> Status {
    if (matrix_kernel(matrix.type, matrix.cols, n)) {
      TensorView work;
      COOKILLM_ASSIGN_OR_RETURN(
          work, workspace(backend, scratch, linear_workspace_bytes(backend, matrix, n)));
      return by_parts(matrix, out, [&](const TensorView& weights, const TensorView& part_out) {
        return ggml_matmul(backend, part_out, weights, matrix.type, in, work);
      });
    }
    TensorView activations;
    COOKILLM_ASSIGN_OR_RETURN(activations, activations_q8(backend, scratch, in, q8));
    return matvec(backend, out, matrix, activations);
  });
}

Status expert_linear(Backend& backend, DeviceArena& scratch, const TensorView& out,
                     const TensorView& in, const TensorView& ids, const ExpertMatrices& experts,
                     const TensorView& q8) {
  const std::int64_t n = out.shape()[0];
  return with_scratch(scratch, [&]() -> Status {
    if (experts_matrix_kernel(experts.type, n)) {
      TensorView work;
      COOKILLM_ASSIGN_OR_RETURN(
          work, workspace(backend, scratch,
                          expert_linear_workspace_bytes(backend, experts, n, ids.shape()[1])));
      return ggml_matmul_experts(backend, out, experts.data, experts.type, in, ids, work);
    }
    TensorView activations;
    COOKILLM_ASSIGN_OR_RETURN(activations, activations_q8(backend, scratch, in, q8));
    return by_rows(n, ggml_matvec_experts_max_tokens(experts.type), Three{out, activations, ids},
                   [&](const Three& rows) {
                     return ggml_matvec_experts(backend, rows[0], experts.data, experts.type,
                                                rows[1], rows[2]);
                   });
  });
}

Status swiglu_linear(Backend& backend, DeviceArena& scratch, const TensorView& out,
                     const TensorView& in, const Matrix& gate, const Matrix& up,
                     const TensorView& q8) {
  const std::int64_t n = out.shape()[0];
  return with_scratch(scratch, [&]() -> Status {
    if (fused_pair(gate, up)) {
      if (matrix_kernel(gate.type, gate.cols, n)) {
        TensorView work;
        COOKILLM_ASSIGN_OR_RETURN(
            work, workspace(backend, scratch, swiglu_linear_workspace_bytes(backend, gate, up, n)));
        return ggml_matmul_glu(backend, out, gate.data, up.data, gate.type, in, work);
      }
      TensorView activations;
      COOKILLM_ASSIGN_OR_RETURN(activations, activations_q8(backend, scratch, in, q8));
      return by_rows(n, ggml_matvec_max_cols(gate.type, gate.cols), Two{out, activations},
                     [&](const Two& rows) {
                       return ggml_matvec_glu(backend, rows[0], gate.data, up.data, gate.type,
                                              rows[1]);
                     });
    }
    TensorView up_out;
    COOKILLM_ASSIGN_OR_RETURN(up_out, allocate(backend, scratch, DType::kF32, out.shape()));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, out, in, gate, q8));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, up_out, in, up, q8));
    return swiglu_f32(backend, out, out, up_out);
  });
}

Status expert_swiglu_linear(Backend& backend, DeviceArena& scratch, const TensorView& out,
                            const TensorView& in, const TensorView& ids, const ExpertMatrices& gate,
                            const ExpertMatrices& up, const TensorView& q8) {
  const std::int64_t n = out.shape()[0];
  return with_scratch(scratch, [&]() -> Status {
    if (up.type == gate.type) {
      if (experts_matrix_kernel(gate.type, n)) {
        TensorView work;
        COOKILLM_ASSIGN_OR_RETURN(work, workspace(backend, scratch,
                                                  expert_swiglu_linear_workspace_bytes(
                                                      backend, gate, up, n, ids.shape()[1])));
        return ggml_matmul_experts_glu(backend, out, gate.data, up.data, gate.type, in, ids, work);
      }
      TensorView activations;
      COOKILLM_ASSIGN_OR_RETURN(activations, activations_q8(backend, scratch, in, q8));
      return by_rows(n, ggml_matvec_experts_max_tokens(gate.type), Three{out, activations, ids},
                     [&](const Three& rows) {
                       return ggml_matvec_experts_glu(backend, rows[0], gate.data, up.data,
                                                      gate.type, rows[1], rows[2]);
                     });
    }
    TensorView up_out;
    COOKILLM_ASSIGN_OR_RETURN(up_out, allocate(backend, scratch, DType::kF32, out.shape()));
    COOKILLM_RETURN_IF_ERROR(expert_linear(backend, scratch, out, in, ids, gate, q8));
    COOKILLM_RETURN_IF_ERROR(expert_linear(backend, scratch, up_out, in, ids, up, q8));
    return swiglu_f32(backend, out, out, up_out);
  });
}

} // namespace cookillm::qwen4
