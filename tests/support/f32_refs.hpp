#pragma once

// References written by tools/ref/make_f32_refs.sh: llama.cpp's products of the checkpoint's BF16
// and F32 weight matrices at prompt sizes, with the weights read back from the checkpoint named
// in host.env.

#include "core/dtype.hpp"
#include "core/status.hpp"
#include "support/kernel_refs.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cookillm::testing {

struct F32Ref {
  DType dtype = DType::kF32; // of the weights, BF16 or F32
  std::string tensor;
  std::int64_t rows = 0;
  std::int64_t cols = 0;
  std::vector<std::uint8_t> weights; // the whole tensor, [rows, cols]
  std::vector<ProductCase> cases;
};

// One reference per type and shape of matrix in the checkpoint. kNotFound says what is missing
// (host.env settings or reference files), for a test to skip with.
Result<std::vector<F32Ref>> load_f32_refs();

} // namespace cookillm::testing
