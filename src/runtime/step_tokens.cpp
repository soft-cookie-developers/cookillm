#include "runtime/step_tokens.hpp"

#include <string>

namespace cookillm {

Result<int> largest_fitting_step(const std::function<std::size_t(int)>& bytes_for,
                                 std::size_t budget, int least, int most) {
  if (least <= 0 || least > most) {
    return Status(StatusCode::kInvalidArgument, "largest_fitting_step: steps of " +
                                                    std::to_string(least) + " to " +
                                                    std::to_string(most) + " tokens");
  }
  for (int step = kLargestStepTokens; step > least; step /= 2) {
    if (step <= most && bytes_for(step) <= budget) {
      return step;
    }
  }
  if (bytes_for(least) <= budget) {
    return least;
  }
  return Status(StatusCode::kOutOfMemory, "a step of " + std::to_string(least) + " tokens needs " +
                                              std::to_string(bytes_for(least)) +
                                              " bytes, more than the " + std::to_string(budget) +
                                              " free");
}

} // namespace cookillm
