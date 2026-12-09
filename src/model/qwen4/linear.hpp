#pragma once

// The weight matrices of a GGUF checkpoint on the device, and their products with float32
// activations: block-quantized matrices through quantize_q8_1 and ggml_matvec, BF16 and F32
// matrices through f32_linear, which is how llama.cpp's CUDA backend runs each kind in decode.

#include "core/backend.hpp"
#include "core/device_arena.hpp"
#include "core/ggml_type.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"
#include "io/gguf_checkpoint.hpp"

#include <cstdint>
#include <span>
#include <string>

namespace cookillm::qwen4 {

// A [rows, cols] matrix: U8 [rows, row_bytes] for a block-quantized type, BF16 or F32 [rows,
// cols] otherwise.
struct Matrix {
  TensorView data;
  GgmlType type = GgmlType::kF32;
  std::int64_t rows = 0;
  std::int64_t cols = 0;

  bool quantized() const { return type != GgmlType::kBF16 && type != GgmlType::kF32; }
};

// One [rows, cols] matrix per expert, block-quantized: U8 [experts, rows, row_bytes].
struct ExpertMatrices {
  TensorView data;
  GgmlType type = GgmlType::kF32;
  std::int64_t experts = 0;
  std::int64_t rows = 0;
  std::int64_t cols = 0;
};

// Copies the checkpoint tensor `name` into `arena`. A tensor of ggml shape [cols, rows] is a
// matrix; a vector of n values loads as [1, n]. Fails when it is absent, when its type is not one
// the products run, or when `rows` (if given, as -1 otherwise) or `cols` disagree.
Result<Matrix> load_matrix(Backend& backend, DeviceArena& arena, const GgufCheckpoint& checkpoint,
                           const std::string& name, std::int64_t rows, std::int64_t cols);

// One tensor of a stack: its name and the rows it must have.
struct StackedPart {
  std::string name;
  std::int64_t rows = 0;
};

// Copies the checkpoint tensors `parts`, which share a type and `cols`, into `arena` as one
// matrix, their rows one after another in order. A product with it computes every row as the
// product with its own tensor does, so its output holds those products side by side: one launch
// for matrices that multiply the same activations.
Result<Matrix> load_stacked(Backend& backend, DeviceArena& arena, const GgufCheckpoint& checkpoint,
                            std::span<const StackedPart> parts, std::int64_t cols);

// Copies the expert tensor `name` (ggml shape [cols, rows, experts]) into `arena`.
Result<ExpertMatrices> load_experts(Backend& backend, DeviceArena& arena,
                                    const GgufCheckpoint& checkpoint, const std::string& name,
                                    std::int64_t experts, std::int64_t rows, std::int64_t cols);

// Copies the F32 tensor `name` into `arena` as a contiguous F32 view of `shape`, which must hold
// the same number of values. A BF16 tensor is widened to F32 on the way.
Result<TensorView> load_f32(Backend& backend, DeviceArena& arena, const GgufCheckpoint& checkpoint,
                            const std::string& name, const Dims& shape);

// A contiguous tensor from `arena`.
Result<TensorView> allocate(Backend& backend, DeviceArena& arena, DType dtype, const Dims& shape);

// Room in `scratch` for the q8_1 form of activations F32 [n, cols], for a kernel that writes it as
// it produces the activations.
Result<TensorView> allocate_q8(Backend& backend, DeviceArena& scratch, std::int64_t n,
                               std::int64_t cols);

// The q8_1 form of activations F32 [n, cols] that quantized products read, from `scratch`.
Result<TensorView> quantize(Backend& backend, DeviceArena& scratch, const TensorView& in);

// out (F32 [n, rows]) = in (F32 [n, cols]) times the matrix transposed. `q8`, when not empty, is
// quantize(in), made once and shared by the products that read the same activations; otherwise a
// quantized matrix quantizes `in` into `scratch` itself.
Status linear(Backend& backend, DeviceArena& scratch, const TensorView& out, const TensorView& in,
              const Matrix& matrix, const TensorView& q8 = TensorView());

// out (F32 [n, slots, rows]) = for each token t and slot s, expert ids[t][s] times the activations
// `q8` (U8 [n, n_in, cols / 32 * 36]) row s % n_in.
Status expert_linear(Backend& backend, const TensorView& out, const TensorView& q8,
                     const TensorView& ids, const ExpertMatrices& experts);

// out (F32 [n, rows]) = silu(in times gate transposed) * (in times up transposed), the first half
// of a SwiGLU feed-forward. Two quantized matrices of one type run as one fused product, as
// llama.cpp runs them; other pairs as two products and swiglu_f32. `q8` as for linear.
Status swiglu_linear(Backend& backend, DeviceArena& scratch, const TensorView& out,
                     const TensorView& in, const Matrix& gate, const Matrix& up,
                     const TensorView& q8 = TensorView());

// out (F32 [n, slots, rows]) = silu(gate) * up for the experts ids chooses, as expert_linear
// chooses them; fused when gate and up share a type.
Status expert_swiglu_linear(Backend& backend, DeviceArena& scratch, const TensorView& out,
                            const TensorView& q8, const TensorView& ids, const ExpertMatrices& gate,
                            const ExpertMatrices& up);

} // namespace cookillm::qwen4
