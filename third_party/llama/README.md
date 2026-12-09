# llama.cpp's tokenizer and chat-template engine

The vocabulary code that turns text into token ids and back, and the Jinja engine that renders a
checkpoint's chat template, so that cookiLLM reads a prompt exactly as llama.cpp does.
tools/golden/check_text.py checks this on every golden prompt.

Source: llama.cpp commit 7c02357ab206c079d3aa1a7b58fb8319126ac7c4
(https://github.com/ggml-org/llama.cpp). Copyright (c) 2023-2026 The ggml authors. Licensed under
the MIT License, copied here as LICENSE.

Copied unmodified:

| Here | In llama.cpp |
|---|---|
| upstream/src/{llama-vocab.h, llama-vocab.cpp, llama-arch.h, llama-arch.cpp, llama-impl.h, llama-ext.h, unicode.h, unicode.cpp, unicode-data.h, unicode-data.cpp} | src/ (same names) |
| upstream/include/{llama.h, ggml-cpu.h, ggml-opt.h} | include/llama.h, ggml/include/ (same names) |
| upstream/common/{unicode.h, unicode.cpp, json.h, json.cpp} | common/ (same names) |
| upstream/common/jinja/{caps, lexer, parser, runtime, string, value}.{h,cpp}, utils.h | common/jinja/ (same names) |

The ggml headers these include (ggml.h, gguf.h and the like) are the ones already vendored in
third_party/ggml/upstream/include. json.cpp is built over third_party/nlohmann.

Added here, in shim/, are the pieces of llama.cpp those files call, without the model loader:

- gguf_metadata.cpp and llama_shim.hpp: the read side of gguf.cpp's API (gguf_find_key,
  gguf_get_arr_str, gguf_get_val_u32 and the like) over metadata the caller has already read from
  a GGUF file, so the file is parsed once, by cookiLLM's own reader.
- llama-model-loader.h: a llama_model_loader holding that metadata, with the get_key calls
  llama_vocab::load makes. Types must match exactly, as llama.cpp requires.
- llama_impl.cpp: format(), replace_all() and the LLAMA_LOG sink from src/llama-impl.cpp. Only
  warnings and errors reach stderr.

ggml_abort comes from third_party/ggml/shim/ggml_abort.cpp.

CMakeLists.txt builds two static libraries, both SYSTEM so the vendored code is not held to this
project's warning flags: cookillm_llama_vocab and cookillm_llama_jinja. They stay apart because
each has its own "unicode.h" (src/ and common/). src/text wraps them behind cookiLLM's Status
(Tokenizer, ChatTemplate), and nothing else includes them.

A rendered prompt is one string, tokenized with special-token text parsed, as llama-server does
(server-common.cpp sends `prompt().str()`). Message text that spells out a control token
therefore becomes that token there and here alike.

To update: copy the same files from the new commit, rerun tools/golden/check_text.py, and keep the
shim in step with what llama_vocab::load and the Jinja engine call.
