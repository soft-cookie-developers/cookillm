#pragma once

// Stands in for llama.cpp's src/llama-model-loader.h where llama-vocab.cpp includes it: the GGUF
// metadata and get_key, as llama.cpp's loader reads them, without tensors, files or overrides.

#include "gguf.h"
#include "llama-arch.h"

#include <string>

struct llama_model_loader {
  llama_model_loader(gguf_context* metadata, llm_arch arch) : metadata(metadata), llm_kv(arch) {}

  gguf_context* metadata;
  LLM_KV llm_kv;

  // As llama.cpp's: false when the key is absent and not required; std::runtime_error when it is
  // absent and required, or holds another type than T. Defined for bool, float, uint32_t,
  // int32_t and std::string.
  template <typename T> bool get_key(const std::string& key, T& result, bool required = true);

  template <typename T> bool get_key(enum llm_kv kid, T& result, bool required = true) {
    return get_key(llm_kv(kid), result, required);
  }
};
