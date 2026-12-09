#pragma once

// The command line of cookillm-perplexity.

#include "../common/device.hpp"
#include "core/status.hpp"
#include "model/qwen4/attention.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cookillm::perplexity {

struct Options {
  std::string model_path;
  std::vector<std::int32_t> ids;
  int context = 0;     // tokens per chunk
  int chunks = 0;      // chunks scored, 0 for as many as the ids hold
  int step_tokens = 0; // 0 for the largest that fits
  qwen4::KvFormat kv = qwen4::KvFormat::kF16;
  std::string out_path; // the per-position records, if given
  apps::DeviceChoice device = apps::DeviceChoice::kCuda;
};

const char* usage();

// Parses argv. kInvalidArgument names the flag at fault.
Result<Options> parse_options(int argc, const char* const* argv);

} // namespace cookillm::perplexity
