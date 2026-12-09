# nlohmann/json 3.12.0, vendored as its single header. Marked SYSTEM so its internals are not
# held to this project's warning flags.
add_library(cookillm_json INTERFACE)
target_include_directories(cookillm_json SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

# ggml's block layouts and lookup tables from llama.cpp, for the host and CUDA quant kernels.
# SYSTEM for the same reason.
add_library(cookillm_ggml INTERFACE)
target_include_directories(cookillm_ggml SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/include)

# ggml_abort, which the vendored llama.cpp sources call on a failed assertion (ggml/README.md).
add_library(cookillm_ggml_abort STATIC ggml/shim/ggml_abort.cpp)
target_include_directories(cookillm_ggml_abort SYSTEM PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/ggml/upstream/include)

# llama.cpp's tokenizer and Jinja engine (llama/README.md).
add_subdirectory(llama)

if(COOKILLM_ENABLE_CUDA)
  add_subdirectory(marlin)
  add_subdirectory(ggml)
endif()
