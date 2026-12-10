#pragma once

// The command line of cookillm-serve.

#include "../common/device.hpp"
#include "core/status.hpp"
#include "model/qwen4/attention.hpp"

#include <string>

namespace cookillm::serve {

struct Options {
  std::string model; // a Qwen4 GGUF checkpoint's first shard
  std::string host = "127.0.0.1";
  int port = 8080;
  // The model name /v1/models lists; empty for the checkpoint's file name.
  std::string alias;
  // Requests served at once, each with a sequence of its own, and the tokens each holds.
  int slots = 2;
  int context = 131072;
  qwen4::KvFormat kv = qwen4::KvFormat::kQ4_0;
  // Tokens per step; 0 for the largest that fits.
  int step_tokens = 0;
  apps::DeviceChoice device = apps::DeviceChoice::kCuda;
  // Speculative steps with the checkpoint's multi-token prediction block.
  bool mtp = false;
  // Read the whole n-gram table into the page cache at startup.
  bool warm_ngram = true;
};

const char* usage();

// Parses argv. kInvalidArgument names the flag at fault.
Result<Options> parse_options(int argc, const char* const* argv);

} // namespace cookillm::serve
