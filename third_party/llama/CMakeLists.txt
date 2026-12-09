# llama.cpp's tokenizer and chat-template engine, from the unmodified sources in upstream/, with
# shim/ standing in for the model loader, gguf.cpp and the logging of llama-impl.cpp (see
# README.md). Built as llama.cpp builds them, apart from the C++ standard, and SYSTEM, so the
# vendored code is not held to this project's warning flags.

# The vocabulary: llama-vocab.cpp and the unicode tables it splits text with. Its "unicode.h" is
# src/unicode.h, so this target keeps upstream/common off its include path.
add_library(cookillm_llama_vocab STATIC
  upstream/src/llama-vocab.cpp
  upstream/src/llama-arch.cpp
  upstream/src/unicode.cpp
  upstream/src/unicode-data.cpp
  shim/gguf_metadata.cpp
  shim/llama_impl.cpp)
target_include_directories(cookillm_llama_vocab SYSTEM PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/shim
  ${CMAKE_CURRENT_SOURCE_DIR}/upstream/src
  ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include
  ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/upstream/include)
target_link_libraries(cookillm_llama_vocab PUBLIC cookillm_ggml_abort)

# The Jinja engine of common/jinja, with the UTF-8 helpers and the JSON wrapper it reads input
# through. Its "unicode.h" is common/unicode.h.
add_library(cookillm_llama_jinja STATIC
  upstream/common/unicode.cpp
  upstream/common/json.cpp
  upstream/common/jinja/caps.cpp
  upstream/common/jinja/lexer.cpp
  upstream/common/jinja/parser.cpp
  upstream/common/jinja/runtime.cpp
  upstream/common/jinja/string.cpp
  upstream/common/jinja/value.cpp)
target_include_directories(cookillm_llama_jinja SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/upstream/common
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/upstream/include)
target_link_libraries(cookillm_llama_jinja PUBLIC cookillm_json cookillm_ggml_abort)
