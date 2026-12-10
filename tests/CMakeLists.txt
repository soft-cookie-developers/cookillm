include(FetchContent)
# Uses the system GoogleTest when present; otherwise fetches the pinned release.
FetchContent_Declare(googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.17.0
  GIT_SHALLOW TRUE
  FIND_PACKAGE_ARGS NAMES GTest)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)

add_library(cookillm_test_support STATIC
  support/temp_dir.cpp
  support/npy.cpp
  support/host_env.cpp
  support/compare.cpp
  support/refs.cpp
  support/checkpoint_view.cpp
  support/decode_plan.cpp
  support/attention_run.cpp
  support/attention_bounds.cpp
  support/error_bounds.cpp
  support/deltanet_run.cpp
  support/deltanet_bounds.cpp
  support/model_run.cpp
  support/model_checks.cpp
  support/gguf_refs.cpp
  support/kernel_refs.cpp
  support/mmvq_refs.cpp
  support/mmq_refs.cpp
  support/f32_refs.cpp
  support/gdn_refs.cpp
  support/sparse_attention_ref.cpp)
target_include_directories(cookillm_test_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(cookillm_test_support
  PRIVATE COOKILLM_HOST_ENV_PATH="${PROJECT_SOURCE_DIR}/host.env")
target_link_libraries(cookillm_test_support
  PUBLIC GTest::gtest cookillm_core cookillm_io cookillm_model cookillm_runtime
  PRIVATE cookillm_warnings)

add_executable(cookillm_core_tests
  core/status_test.cpp
  core/device_test.cpp
  core/dtype_test.cpp
  core/ggml_type_test.cpp
  core/half_test.cpp
  core/tensor_view_test.cpp
  core/device_buffer_test.cpp
  core/device_arena_test.cpp
  core/backend_test.cpp)
target_link_libraries(cookillm_core_tests PRIVATE cookillm_core GTest::gtest_main cookillm_warnings)
gtest_discover_tests(cookillm_core_tests)

add_executable(cookillm_io_tests
  io/safetensors_writer.cpp
  io/safetensors_test.cpp
  io/checkpoint_test.cpp
  io/gguf_writer.cpp
  io/gguf_test.cpp
  io/gguf_checkpoint_test.cpp
  io/model_config_test.cpp
  io/generation_config_test.cpp)
target_link_libraries(cookillm_io_tests
  PRIVATE cookillm_io cookillm_test_support GTest::gtest_main cookillm_warnings)
gtest_discover_tests(cookillm_io_tests)

add_executable(cookillm_kernel_tests
  kernels/dequant_test.cpp
  kernels/ggml_matvec_test.cpp
  kernels/linear_test.cpp
  kernels/marlin_scale_layout_test.cpp
  kernels/embedding_test.cpp
  kernels/norm_test.cpp
  kernels/rope_test.cpp
  kernels/elementwise_test.cpp
  kernels/attention_test.cpp
  kernels/gated_delta_test.cpp
  kernels/int8_linear_test.cpp
  kernels/qsa_indexer_test.cpp
  kernels/qwen4_kernels_test.cpp
  kernels/kv_q4_0_test.cpp
  model/qwen4_linear_test.cpp
  model/qwen4_step_test.cpp
  model/weights_test.cpp
  io/gguf_writer.cpp
  io/safetensors_writer.cpp)
target_include_directories(cookillm_kernel_tests PRIVATE core io)
target_link_libraries(cookillm_kernel_tests
  PRIVATE cookillm_kernels cookillm_model cookillm_test_support GTest::gtest_main cookillm_warnings)
gtest_discover_tests(cookillm_kernel_tests)

add_executable(cookillm_runtime_tests
  runtime/sampler_test.cpp
  runtime/batch_scheduler_test.cpp
  runtime/recording_cache_test.cpp
  runtime/sequences_test.cpp
  runtime/logprobs_test.cpp
  runtime/step_tokens_test.cpp)
target_link_libraries(cookillm_runtime_tests
  PRIVATE cookillm_runtime GTest::gtest_main cookillm_warnings)
gtest_discover_tests(cookillm_runtime_tests)

# The tokenizer and chat template through llama.cpp's own code: small templates, and the
# checkpoint's own where host.env names it.
add_executable(cookillm_text_tests
  text/chat_template_test.cpp
  text/tokenizer_test.cpp
  text/text_stream_test.cpp)
target_link_libraries(cookillm_text_tests
  PRIVATE cookillm_text cookillm_test_support GTest::gtest_main cookillm_warnings)
gtest_discover_tests(cookillm_text_tests)

# The pieces the apps share that need no model.
add_executable(cookillm_app_tests apps/token_ids_test.cpp)
target_include_directories(cookillm_app_tests PRIVATE ${PROJECT_SOURCE_DIR}/apps)
target_link_libraries(cookillm_app_tests
  PRIVATE cookillm_app_common GTest::gtest_main cookillm_warnings)
gtest_discover_tests(cookillm_app_tests)

# Host kernels against references from tools/ref on real checkpoint rows. Skips without host.env
# settings or reference files.
add_executable(cookillm_reference_tests
  reference/dequant_reference_test.cpp
  reference/ggml_dequant_reference_test.cpp
  reference/int4_linear_reference_test.cpp
  reference/layer_ops_reference_test.cpp
  reference/full_attention_reference_test.cpp
  reference/gated_deltanet_reference_test.cpp
  reference/model_reference_test.cpp)
target_link_libraries(cookillm_reference_tests
  PRIVATE cookillm_kernels cookillm_model cookillm_test_support GTest::gtest_main cookillm_warnings)
gtest_discover_tests(cookillm_reference_tests)

# Tests that run on the GPU, only when asked for: the GPU is normally busy serving.
option(COOKILLM_GPU_TESTS "Build and register the tests that run on the GPU" OFF)
if(COOKILLM_GPU_TESTS)
  if(NOT COOKILLM_ENABLE_CUDA)
    message(FATAL_ERROR "COOKILLM_GPU_TESTS needs COOKILLM_ENABLE_CUDA")
  endif()
  add_executable(cookillm_gpu_tests
    gpu/cuda_backend_test.cpp
    gpu/int4_linear_gpu_test.cpp
    gpu/ggml_dequant_gpu_test.cpp
    gpu/ggml_matvec_gpu_test.cpp
    gpu/ggml_matmul_gpu_test.cpp
    gpu/iq1_m_experts_gpu_test.cpp
    gpu/f32_matmul_gpu_test.cpp
    gpu/gated_delta_chunked_gpu_test.cpp
    gpu/attention_prefill_gpu_test.cpp
    gpu/layer_ops_gpu_test.cpp
    gpu/full_attention_gpu_test.cpp
    gpu/gated_deltanet_gpu_test.cpp
    gpu/model_gpu_test.cpp
    gpu/qsa_indexer_gpu_test.cpp
    gpu/qwen4_kernels_gpu_test.cpp
    gpu/qwen4_scratch_gpu_test.cpp)
  target_link_libraries(cookillm_gpu_tests
    PRIVATE cookillm_kernels cookillm_model cookillm_qwen4 cookillm_test_support GTest::gtest_main
            cookillm_warnings)
  # Discovered when ctest runs, not at build time, so building never starts the binary.
  gtest_discover_tests(cookillm_gpu_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS gpu)
endif()

# The C++ loader against the stdlib-only Python reader, byte for byte, on the real checkpoint.
# Skipped (exit 77) when host.env does not name a model directory.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME inspect_listing_matches_python
  COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/integration/compare_listing.sh
          $<TARGET_FILE:cookillm-inspect>
          ${Python3_EXECUTABLE}
          ${PROJECT_SOURCE_DIR}/tools/ref/list_tensors.py
          ${PROJECT_SOURCE_DIR}/host.env)
set_tests_properties(inspect_listing_matches_python PROPERTIES SKIP_RETURN_CODE 77)

# The GGUF parser against llama.cpp's gguf-py, byte for byte, on the real GGUF checkpoint. Skipped
# (exit 77) when host.env does not name it.
add_test(NAME inspect_gguf_listing_matches_gguf_py
  COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/integration/compare_gguf_listing.sh
          $<TARGET_FILE:cookillm-inspect>
          ${PROJECT_SOURCE_DIR}/tools/ref/list_gguf.py
          ${PROJECT_SOURCE_DIR}/host.env)
set_tests_properties(inspect_gguf_listing_matches_gguf_py PROPERTIES SKIP_RETURN_CODE 77)
