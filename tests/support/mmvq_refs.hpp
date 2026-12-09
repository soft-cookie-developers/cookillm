#pragma once

// References written by tools/ref/make_mmvq_refs.sh: llama.cpp's CUDA matrix-vector kernels on
// rows of real GGUF tensors, with the rows' bytes read back from the checkpoint named in host.env.

#include "core/ggml_type.hpp"
#include "core/status.hpp"
#include "support/npy.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cookillm::testing {

// One product: the float activations llama.cpp was given and its result.
struct MmvqCase {
  std::int64_t n_in = 1;         // activation rows per token (expert products only)
  std::int64_t tokens = 1;       // activation columns, or tokens of an expert product
  std::vector<std::int32_t> ids; // [tokens, slots], expert products only
  NpyF32 x;                      // [tokens, cols] or [tokens, n_in, cols]
  NpyF32 out;                    // [tokens, rows] or [tokens, slots, rows]
};

struct MmvqRef {
  GgmlType type = GgmlType::kF32;
  std::string tensor;
  std::int64_t cols = 0;
  std::int64_t rows = 0;
  std::int64_t row_bytes = 0;
  std::vector<std::uint8_t> weights;    // [rows, row_bytes]
  std::vector<std::uint8_t> up_weights; // the next rows of the tensor, the up half of the SwiGLU
  std::vector<MmvqCase> plain;
  std::vector<MmvqCase> glu; // silu(weights . x) * (up_weights . x), one case per column count

  // Experts cut out of the first 3D tensor of the type and row length, when it has one.
  std::string expert_tensor;
  std::int64_t expert_cols = 0;
  std::int64_t expert_row_bytes = 0;
  std::int64_t expert_rows = 0;
  std::int64_t experts = 0;
  std::int64_t slots = 0;
  std::vector<std::uint8_t> expert_weights;    // [experts, expert_rows, expert_row_bytes]
  std::vector<std::uint8_t> expert_up_weights; // the next expert_rows rows of each expert
  std::vector<MmvqCase> expert_cases;
  std::vector<MmvqCase> expert_glu_cases; // the SwiGLU form of each expert case, in order
};

// One reference per block type and row length in the checkpoint. kNotFound says what is missing
// (host.env settings or reference files), for a test to skip with.
Result<std::vector<MmvqRef>> load_mmvq_refs();

} // namespace cookillm::testing
