#pragma once

// The command line of cookillm-generate.

#include "../common/device.hpp"
#include "core/status.hpp"
#include "model/qwen4/attention.hpp"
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
  // Qwen4: tokens per step of the prompt (0 for the largest that fits), the attention cache format,
  // and the window: tokens the cache holds, at least the prompt and the new tokens (0 for just
  // that).
  int step_tokens = 0;
  qwen4::KvFormat kv = qwen4::KvFormat::kF16;
  int context = 0;
  // Qwen4: speculative steps with the checkpoint's multi-token prediction block.
  bool mtp = false;
  // Qwen4: read the whole n-gram table into the page cache before the prompt.
  bool warm_ngram = false;
};

// The usage text.
const char* usage();

// Parses argv. kInvalidArgument names the flag at fault.
Result<Options> parse_options(int argc, const char* const* argv);

} // namespace cookillm::generate
