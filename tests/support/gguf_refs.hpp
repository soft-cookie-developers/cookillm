#pragma once

// References written by tools/ref/dequant_gguf.py: rows of real GGUF tensors with their bytes read
// back from the checkpoint named in host.env.

#include "core/ggml_type.hpp"
#include "core/status.hpp"
#include "support/npy.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cookillm::testing {

struct GgufDequantRef {
  GgmlType type = GgmlType::kF32;
  std::string tensor;
  std::int64_t cols = 0;
  std::int64_t row_bytes = 0;
  // The rows' blocks as stored, [rows, row_bytes], the ranges one after another.
  std::vector<std::uint8_t> blocks;
  // gguf-py's dequantization of the same rows, [rows, cols].
  NpyF32 values;

  std::int64_t rows() const { return values.shape.empty() ? 0 : values.shape[0]; }
};

// One reference per block type in the checkpoint. kNotFound says what is missing (host.env
// settings or reference files), for a test to skip with.
Result<std::vector<GgufDequantRef>> load_gguf_dequant_refs();

} // namespace cookillm::testing
