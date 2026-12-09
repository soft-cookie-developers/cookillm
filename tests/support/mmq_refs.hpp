#pragma once

// References written by tools/ref/make_mmq_refs.sh: llama.cpp's CUDA matrix kernels on rows of
// real GGUF tensors, with the rows' bytes read back from the checkpoint named in host.env.

#include "core/ggml_type.hpp"
#include "core/status.hpp"
#include "support/kernel_refs.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cookillm::testing {

// A product of the first `rows` rows of a reference's tensor.
struct RowsCase {
  std::int64_t rows = 0;
  ProductCase product;
};

struct MmqRef {
  GgmlType type = GgmlType::kF32;
  std::string tensor;
  std::int64_t cols = 0;
  std::int64_t row_bytes = 0;
  std::vector<std::uint8_t> weights; // the first rows of the tensor, as many as the cases read
  std::vector<RowsCase> plain;
  std::vector<RowsCase> glu; // gate the first `rows` rows of `weights`, up the next `rows`

  // Experts cut out of the first 3D tensor of the type and row length, when it has one.
  std::string expert_tensor;
  std::int64_t expert_cols = 0;
  std::int64_t expert_row_bytes = 0;
  std::int64_t expert_rows = 0;
  std::int64_t experts = 0;
  std::int64_t slots = 0;
  std::vector<std::uint8_t> expert_weights;    // [experts, expert_rows, expert_row_bytes]
  std::vector<std::uint8_t> expert_up_weights; // the next expert_rows rows of each expert
  std::vector<ProductCase> expert_cases;
  std::vector<ProductCase> expert_glu_cases; // the SwiGLU form of each expert case, in order
};

// One reference per block type with a matrix kernel and row length in the checkpoint. kNotFound
// says what is missing (host.env settings or reference files), for a test to skip with.
Result<std::vector<MmqRef>> load_mmq_refs();

} // namespace cookillm::testing
