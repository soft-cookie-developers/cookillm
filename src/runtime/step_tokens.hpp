#pragma once

// How many prompt tokens a step takes when the caller does not say: the largest step whose memory
// fits. Larger steps give each expert more rows, so its matrix kernels run wider tiles; at 262K
// a fill takes 95 s in steps of 512 and 76 s in steps of 2048. Every per-step buffer grows with
// the step, so at 1M only 256 fits on 24 GB.

#include "core/status.hpp"

#include <cstddef>
#include <functional>

namespace cookillm {

// The largest step tried: past it the expert kernels' tiles are full and the gain flattens.
inline constexpr int kLargestStepTokens = 2048;

// The largest of kLargestStepTokens, half that, and so on, no larger than `most` and no smaller
// than `least`, then `least` itself, whose `bytes_for(step)` fits in `budget`. kOutOfMemory when
// not even `least` fits; kInvalidArgument when `least` is not positive or exceeds `most`.
Result<int> largest_fitting_step(const std::function<std::size_t(int)>& bytes_for,
                                 std::size_t budget, int least, int most);

} // namespace cookillm
