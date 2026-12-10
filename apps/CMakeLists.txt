add_executable(cookillm-inspect inspect/main.cpp inspect/report.cpp)
target_link_libraries(cookillm-inspect PRIVATE cookillm_io cookillm_warnings)
if(COOKILLM_ENABLE_CUDA)
  target_link_libraries(cookillm-inspect PRIVATE cookillm_core_cuda)
endif()

add_executable(cookillm-text text/main.cpp)
target_link_libraries(cookillm-text PRIVATE cookillm_text cookillm_json cookillm_warnings)

# What the model-running apps share: choosing a backend, loading a model directory, reading ids.
add_library(cookillm_app_common STATIC
  common/device.cpp
  common/token_ids.cpp
  common/loaded_model.cpp
  common/loaded_qwen4.cpp)
target_link_libraries(cookillm_app_common
  PUBLIC cookillm_runtime
  PRIVATE cookillm_warnings)
if(COOKILLM_ENABLE_CUDA)
  target_link_libraries(cookillm_app_common PUBLIC cookillm_core_cuda)
endif()

add_executable(cookillm-generate generate/main.cpp generate/options.cpp)
target_link_libraries(cookillm-generate PRIVATE cookillm_app_common cookillm_warnings)

# An OpenAI-style chat server: /v1/chat/completions, streamed or not, over the batch scheduler.
add_executable(cookillm-serve
  serve/main.cpp
  serve/options.cpp
  serve/chat_request.cpp
  serve/chat_service.cpp
  serve/openai_api.cpp)
target_link_libraries(cookillm-serve
  PRIVATE cookillm_app_common cookillm_text cookillm_httplib cookillm_json cookillm_warnings)

add_executable(cookillm-score score/main.cpp score/options.cpp)
target_link_libraries(cookillm-score PRIVATE cookillm_app_common cookillm_warnings)

add_executable(cookillm-perplexity perplexity/main.cpp perplexity/options.cpp)
target_link_libraries(cookillm-perplexity PRIVATE cookillm_app_common cookillm_warnings)

# Timing of kernels on synthetic inputs of Qwen4's shape, beside llama.cpp's.
if(COOKILLM_ENABLE_CUDA)
  add_executable(cookillm-bench-attention-prefill bench/attention_prefill.cpp)
  target_link_libraries(cookillm-bench-attention-prefill
    PRIVATE cookillm_kernels cookillm_core_cuda cookillm_warnings)
endif()

# How often the multi-token prediction block's draft is the token the trunk chooses (issue #62).
add_executable(cookillm-mtp-probe mtp_probe/main.cpp)
target_link_libraries(cookillm-mtp-probe PRIVATE cookillm_app_common cookillm_warnings)

# Greedy decode with and without the MTP block's one-token drafts, timed side by side (issue #62).
add_executable(cookillm-mtp-bench mtp_bench/main.cpp)
target_link_libraries(cookillm-mtp-bench PRIVATE cookillm_app_common cookillm_warnings)
