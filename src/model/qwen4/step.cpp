#include "model/qwen4/step.hpp"

namespace cookillm::qwen4 {

std::vector<Run> find_long_runs(std::span<const std::int32_t> slots) {
  std::vector<Run> runs;
  for (std::size_t start = 0; start < slots.size();) {
    std::size_t end = start + 1;
    while (end < slots.size() && slots[end] == slots[start]) {
      ++end;
    }
    const auto count = static_cast<std::int64_t>(end - start);
    if (count >= kLongRunTokens) {
      runs.push_back(Run{static_cast<std::int64_t>(start), count});
    }
    start = end;
  }
  return runs;
}

} // namespace cookillm::qwen4
