#pragma once

// Products of plain (not block-quantized) weights with more float32 activation rows than
// f32_linear takes, as llama.cpp's CUDA backend computes them for the BF16 and F32 tensors of a
// GGUF checkpoint at prompt sizes: through cuBLAS, the activations rounded to bfloat16 for BF16
// weights with the sums in float32, and TF32 tensor-core math for F32 weights.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm {

// The bytes of workspace f32_matmul needs for n activation rows of `cols` values times weights of
// `dtype`. Zero on the host.
std::int64_t f32_matmul_workspace_bytes(const Backend& backend, DType dtype, std::int64_t n,
                                        std::int64_t cols);

// out = in times the weights transposed.
//
//   out        F32 [n, rows], its rows may be spaced apart (a block of columns of a wider output);
//              its start and row stride are multiples of kF32MatmulOutAlign floats
//   in         F32 [n, cols], contiguous
//   weight     BF16 or F32 [rows, cols], contiguous
//   workspace  U8 [bytes], at least f32_matmul_workspace_bytes; its contents are overwritten
//
// n is more than kF32LinearMaxCols. The host computes the sums in double without rounding.
//
// cuBLAS picks its kernel from the alignment of out as well as the shape, and a kernel for an
// unaligned output rounds differently from the one llama.cpp's contiguous outputs get, so other
// alignments are refused.
inline constexpr std::int64_t kF32MatmulOutAlign = 4; // 16 bytes
Status f32_matmul(Backend& backend, const TensorView& out, const TensorView& in,
                  const TensorView& weight, const TensorView& workspace);

} // namespace cookillm
