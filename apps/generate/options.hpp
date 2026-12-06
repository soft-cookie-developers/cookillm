#pragma once

// The command line of cookillm-generate.

#include "../common/device.hpp"
#include "core/status.hpp"
#include "runtime/sampler.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cookillm::generate {

struct Options {
  std::string model_dir;
  std::vector<std::int32_t> prompt_ids;
  int max_new_tokens = 32;
  SamplingParams sampling;
  apps::DeviceChoice device = apps::DeviceChoice::kCuda;
  bool ignore_eos = false;
};

// The usage text.
const char* usage();

// Parses argv. kInvalidArgument names the flag at fault.
Result<Options> parse_options(int argc, const char* const* argv);

} // namespace cookillm::generate
