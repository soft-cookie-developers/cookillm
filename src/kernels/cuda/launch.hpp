#pragma once

// Limits on launch configurations shared by the CUDA kernels.

#include "core/status.hpp"

#include <cstdint>
#include <string>

namespace cookillm::cuda {

// Ok when `blocks` fits the x dimension of a grid.
inline Status check_grid_x(std::int64_t blocks) {
  constexpr std::int64_t kMaxGridX = 2147483647;
  if (blocks > kMaxGridX) {
    return Status(StatusCode::kInvalidArgument,
                  "launch needs " + std::to_string(blocks) + " blocks, more than a grid holds");
  }
  return Status::ok();
}

} // namespace cookillm::cuda
