#pragma once

// The command line of cookillm-score.

#include "../common/device.hpp"
#include "core/status.hpp"
#include "model/qwen4/attention.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cookillm::score {

struct Options {
  std::string model_dir;
  // The prompt followed by the reference continuation.
  std::vector<std::int32_t> ids;
  int prompt_tokens = 0;
  int top = 64;
  // Qwen4: tokens in one step, the prompt going to both sequences in runs of half as many.
  int step_tokens = 8;
  // Qwen4: how the attention caches hold their values.
  qwen4::KvFormat kv = qwen4::KvFormat::kF16;
  apps::DeviceChoice device = apps::DeviceChoice::kCuda;
};

const char* usage();

// Parses argv. kInvalidArgument names the flag at fault.
Result<Options> parse_options(int argc, const char* const* argv);

} // namespace cookillm::score
