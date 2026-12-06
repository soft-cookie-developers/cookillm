#pragma once

// Reading float32 .npy files written by numpy.save, for comparing against reference tensors.

#include "core/status.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cookillm::testing {

struct NpyF32 {
  std::vector<std::int64_t> shape;
  std::vector<float> values;
};

// Reads a C-order little-endian float32 array ('<f4'). Anything else is a kParseError.
Result<NpyF32> read_npy_f32(const std::string& path);

} // namespace cookillm::testing
