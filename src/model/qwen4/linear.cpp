#include "model/qwen4/linear.hpp"

#include "core/half.hpp"
#include "kernels/f32_activation.hpp"
#include "kernels/f32_linear.hpp"
#include "kernels/ggml_matvec.hpp"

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

// Copies `bytes` into memory from `arena`.
Result<void*> upload(Backend& backend, DeviceArena& arena, std::span<const std::byte> bytes) {
  void* destination = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(destination, arena.allocate(bytes.size()));
  COOKILLM_RETURN_IF_ERROR(backend.copy_to_device(destination, bytes.data(), bytes.size()));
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
  COOKILLM_ASSIGN_OR_RETURN(data, upload(backend, arena, tensor.shard->data(info)));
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
  void* data = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(data, arena.allocate(total));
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
  COOKILLM_ASSIGN_OR_RETURN(data, upload(backend, arena, tensor.shard->data(info)));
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

// The products take a few rows at a time, as many as a decode step has. A step of more rows (a
// prompt run) is multiplied `most` rows at a time: product(views) gets the rows [at, at + count) of
// each of `views`.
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

Status matvec(Backend& backend, const TensorView& out, const Matrix& matrix, const TensorView& q8) {
  return by_rows(out.shape()[0], ggml_matvec_max_cols(matrix.type, matrix.cols), Two{out, q8},
                 [&](const Two& rows) {
                   return ggml_matvec(backend, rows[0], matrix.data, matrix.type, rows[1]);
                 });
}

} // namespace

Status linear(Backend& backend, DeviceArena& scratch, const TensorView& out, const TensorView& in,
              const Matrix& matrix, const TensorView& q8) {
  if (!matrix.quantized()) {
    return by_rows(out.shape()[0], kF32LinearMaxCols, Two{out, in}, [&](const Two& rows) {
      return f32_linear(backend, rows[0], rows[1], matrix.data);
    });
  }
  if (q8.rank() != 0) {
    return matvec(backend, out, matrix, q8);
  }
  const DeviceArena::Mark before = scratch.mark();
  Result<TensorView> made = quantize(backend, scratch, in);
  Status status = made.status();
  if (status.is_ok()) {
    status = matvec(backend, out, matrix, made.value());
  }
  // Work on the backend runs in order: the next user of this memory runs after the product.
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

Status expert_linear(Backend& backend, const TensorView& out, const TensorView& q8,
                     const TensorView& ids, const ExpertMatrices& experts) {
  return by_rows(out.shape()[0], ggml_matvec_experts_max_tokens(experts.type), Three{out, q8, ids},
                 [&](const Three& rows) {
                   return ggml_matvec_experts(backend, rows[0], experts.data, experts.type, rows[1],
                                              rows[2]);
                 });
}

Status swiglu_linear(Backend& backend, DeviceArena& scratch, const TensorView& out,
                     const TensorView& in, const Matrix& gate, const Matrix& up,
                     const TensorView& q8) {
  const DeviceArena::Mark before = scratch.mark();
  const Status status = [&]() -> Status {
    if (gate.quantized() && up.type == gate.type) {
      TensorView activations = q8;
      if (activations.rank() == 0) {
        COOKILLM_ASSIGN_OR_RETURN(activations, quantize(backend, scratch, in));
      }
      return by_rows(out.shape()[0], ggml_matvec_max_cols(gate.type, gate.cols),
                     Two{out, activations}, [&](const Two& rows) {
                       return ggml_matvec_glu(backend, rows[0], gate.data, up.data, gate.type,
                                              rows[1]);
                     });
    }
    TensorView up_out;
    COOKILLM_ASSIGN_OR_RETURN(up_out, allocate(backend, scratch, DType::kF32, out.shape()));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, out, in, gate, q8));
    COOKILLM_RETURN_IF_ERROR(linear(backend, scratch, up_out, in, up, q8));
    return swiglu_f32(backend, out, out, up_out);
  }();
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

Status expert_swiglu_linear(Backend& backend, DeviceArena& scratch, const TensorView& out,
                            const TensorView& q8, const TensorView& ids, const ExpertMatrices& gate,
                            const ExpertMatrices& up) {
  if (up.type == gate.type) {
    return by_rows(out.shape()[0], ggml_matvec_experts_max_tokens(gate.type), Three{out, q8, ids},
                   [&](const Three& rows) {
                     return ggml_matvec_experts_glu(backend, rows[0], gate.data, up.data, gate.type,
                                                    rows[1], rows[2]);
                   });
  }
  const DeviceArena::Mark before = scratch.mark();
  const Status status = [&]() -> Status {
    TensorView up_out;
    COOKILLM_ASSIGN_OR_RETURN(up_out, allocate(backend, scratch, DType::kF32, out.shape()));
    COOKILLM_RETURN_IF_ERROR(expert_linear(backend, out, q8, ids, gate));
    COOKILLM_RETURN_IF_ERROR(expert_linear(backend, up_out, q8, ids, up));
    return swiglu_f32(backend, out, out, up_out);
  }();
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

} // namespace cookillm::qwen4
