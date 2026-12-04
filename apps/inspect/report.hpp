#pragma once

// Text reports for cookillm-inspect.

#include "io/checkpoint.hpp"
#include "io/model_config.hpp"

#include <string>

namespace cookillm::inspect {

// The parsed config, one "key value" per line.
std::string config_summary(const ModelConfig& config);

// Every tensor sorted by name, then per-shard and per-dtype totals. tools/ref/list_tensors.py
// prints the same format; keep the two in step.
//
//   tensor <name> <dtype> [<d0>,<d1>,...] <shard file> <absolute byte offset> <nbytes>
//   shard <file> size <bytes> header <bytes> tensors <count> data <bytes>
//   dtype <dtype> count <count> bytes <bytes>
//   total count <count> bytes <bytes>
std::string tensor_listing(const ShardedCheckpoint& checkpoint);

} // namespace cookillm::inspect
