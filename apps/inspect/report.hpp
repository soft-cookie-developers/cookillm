#pragma once

// Text reports for cookillm-inspect.

#include "io/checkpoint.hpp"
#include "io/gguf_checkpoint.hpp"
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

// The same for a GGUF checkpoint, with each file's metadata. tools/ref/list_gguf.py prints the same
// format from gguf-py; keep the two in step. Dims are in ggml order (ne0 first). Integer and bool
// values print as such; other values print a 64-bit FNV-1a hash of their encoding as stored after
// the type id, so strings, floats and arrays compare exactly without printing megabytes.
//
//   tensor <name> <type> [<ne0>,<ne1>,...] <file> <absolute byte offset> <nbytes>
//   kv <file> <key> <integer type> <value>
//   kv <file> <key> BOOL true|false
//   kv <file> <key> FLOAT32|FLOAT64 fnv1a64:<hex>
//   kv <file> <key> STRING <bytes> fnv1a64:<hex>
//   kv <file> <key> ARRAY <element type> <count> fnv1a64:<hex>
//   shard <file> size <b> version <v> alignment <a> kv <n> tensors <n> data_offset <b> data <b>
//   type <type> count <count> bytes <bytes>
//   total count <count> bytes <bytes>
std::string gguf_listing(const GgufCheckpoint& checkpoint);

} // namespace cookillm::inspect
