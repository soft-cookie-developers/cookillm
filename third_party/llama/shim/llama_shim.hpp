#pragma once

// What cookiLLM hands the vendored llama.cpp tokenizer in place of llama.cpp's model loader: the
// GGUF metadata, as the file stores it. See README.md.

#include "gguf.h"
#include "llama-arch.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace llama_shim {

// One metadata key with its value type id and its value as the file stores it after the type id:
// the scalar, the string with its 64-bit length, or the array's element type, count and elements.
// The bytes must outlive the context made from them.
struct KeyValue {
  std::string_view key;
  std::uint32_t type;
  std::span<const std::byte> encoding;
};

struct ContextDeleter {
  void operator()(gguf_context* context) const { gguf_free(context); }
};
using Context = std::unique_ptr<gguf_context, ContextDeleter>;

// A gguf_context over `metadata` for the gguf.h getters the tokenizer calls. Throws
// std::runtime_error on an encoding that runs past its bytes.
Context make_context(std::span<const KeyValue> metadata);

} // namespace llama_shim
