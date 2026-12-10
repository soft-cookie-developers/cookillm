#pragma once

// CUDA implementation of the products of kernels/ggml_matmul.hpp, through llama.cpp's matrix
// kernels in third_party/ggml. Arguments are already checked by kernels/ggml_matmul.cpp.

#include "core/cuda_backend.hpp"
#include "core/ggml_type.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::cuda {

std::int64_t ggml_matmul_workspace_bytes(const CudaBackend& backend, GgmlType type, std::int64_t n,
                                         std::int64_t rows, std::int64_t cols);

std::int64_t ggml_matmul_experts_workspace_bytes(const CudaBackend& backend, GgmlType type,
                                                 std::int64_t tokens, std::int64_t slots,
                                                 std::int64_t experts, std::int64_t rows,
                                                 std::int64_t cols);

// Whether llama.cpp runs the gate and up products of `in` as one fused MMQ: for gate and up
// matrices shaped like `gate` (U8 [rows, row_bytes], or [experts, rows, row_bytes] with `ids`).
bool ggml_matmul_fuses_glu(const TensorView& gate, GgmlType type, const TensorView& in);
bool ggml_matmul_experts_fuses_glu(const TensorView& gate, GgmlType type, const TensorView& in,
                                   const TensorView& ids);

Status ggml_matmul(CudaBackend& backend, const TensorView& out, const TensorView& weights,
                   GgmlType type, const TensorView& in, const TensorView& workspace);

// The fused kernel only, where ggml_matmul_fuses_glu holds.
Status ggml_matmul_glu(CudaBackend& backend, const TensorView& out, const TensorView& gate,
                       const TensorView& up, GgmlType type, const TensorView& in,
                       const TensorView& workspace);

Status ggml_matmul_experts(CudaBackend& backend, const TensorView& out, const TensorView& weights,
                           GgmlType type, const TensorView& in, const TensorView& ids,
                           const TensorView& workspace);

// The fused kernel only, where ggml_matmul_experts_fuses_glu holds.
Status ggml_matmul_experts_glu(CudaBackend& backend, const TensorView& out, const TensorView& gate,
                               const TensorView& up, GgmlType type, const TensorView& in,
                               const TensorView& ids, const TensorView& workspace);

// out = silu(gate) * up over F32 values of the same shape, rounded as llama.cpp's
// ggml_swiglu_split kernel rounds: the second half of an unfused SwiGLU. out may alias gate.
Status ggml_swiglu(CudaBackend& backend, const TensorView& out, const TensorView& gate,
                   const TensorView& up);

} // namespace cookillm::cuda
