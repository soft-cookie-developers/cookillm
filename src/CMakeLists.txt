# Host-only core: no CUDA headers or runtime, so tests link it without a GPU toolchain dependency.
add_library(cookillm_core STATIC
  core/status.cpp
  core/device.cpp
  core/dtype.cpp
  core/ggml_type.cpp
  core/half.cpp
  core/tensor_view.cpp
  core/allocator.cpp
  core/device_buffer.cpp
  core/device_arena.cpp
  core/backend.cpp
  core/build_info.cpp)
configure_file(config.hpp.in ${CMAKE_CURRENT_BINARY_DIR}/generated/cookillm/config.hpp)
target_include_directories(cookillm_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(cookillm_core PRIVATE cookillm_warnings)

# The CUDA backend: error checks, the cudaMalloc allocator, streams, the cuBLAS handle, the
# backend class and build info.
if(COOKILLM_ENABLE_CUDA)
  add_library(cookillm_core_cuda STATIC
    core/cuda_check.cpp
    core/cuda_allocator.cpp
    core/stream.cpp
    core/cublas_handle.cpp
    core/cuda_backend.cpp
    core/cuda_build_info.cu)
  target_link_libraries(cookillm_core_cuda
    PUBLIC cookillm_core CUDA::cudart CUDA::cublas
    PRIVATE cookillm_warnings)
endif()

# Model files: config.json, safetensors shards and their index, and GGUF files.
add_library(cookillm_io STATIC
  io/json_file.cpp
  io/mapped_file.cpp
  io/safetensors.cpp
  io/checkpoint.cpp
  io/gguf.cpp
  io/gguf_checkpoint.cpp
  io/model_config.cpp
  io/generation_config.cpp)
target_link_libraries(cookillm_io
  PUBLIC cookillm_core cookillm_json
  PRIVATE cookillm_warnings)

# Text: the tokenizer and chat template of a checkpoint, through llama.cpp's own code.
add_library(cookillm_text STATIC
  text/tokenizer.cpp
  text/chat_template.cpp
  text/text_stream.cpp)
target_link_libraries(cookillm_text
  PUBLIC cookillm_core cookillm_io
  PRIVATE cookillm_llama_vocab cookillm_llama_jinja cookillm_json cookillm_warnings)

# Kernels: backend-neutral entry points that check arguments and dispatch, host implementations,
# and CUDA implementations when that backend is built.
add_library(cookillm_kernels STATIC
  kernels/checks.cpp
  kernels/dequant.cpp
  kernels/ggml_matvec.cpp
  kernels/ggml_matmul.cpp
  kernels/linear.cpp
  kernels/embedding.cpp
  kernels/norm.cpp
  kernels/rope.cpp
  kernels/elementwise.cpp
  kernels/attention.cpp
  kernels/dense_linear.cpp
  kernels/gated_delta.cpp
  kernels/int8_linear.cpp
  kernels/f32_linear.cpp
  kernels/f32_matmul.cpp
  kernels/f32_norm.cpp
  kernels/f32_norm_rope.cpp
  kernels/f32_activation.cpp
  kernels/f32_rope.cpp
  kernels/hyper_connection.cpp
  kernels/moe_routing.cpp
  kernels/qsa_indexer.cpp
  kernels/gated_delta_f32.cpp
  kernels/gated_delta_chunked.cpp
  kernels/attention_f16kv.cpp
  kernels/attention_prefill_ggml.cpp
  kernels/attention_prefill_f16kv.cpp
  kernels/ngram_embedding.cpp
  kernels/row_gather.cpp
  kernels/kv_q4_0.cpp
  kernels/host/dequant_int4.cpp
  kernels/host/ggml_dequant.cpp
  kernels/host/ggml_matvec.cpp
  kernels/host/ggml_matmul.cpp
  kernels/host/int4_linear.cpp
  kernels/host/embedding.cpp
  kernels/host/norm.cpp
  kernels/host/rope.cpp
  kernels/host/elementwise.cpp
  kernels/host/attention.cpp
  kernels/host/dense_linear.cpp
  kernels/host/gated_delta.cpp
  kernels/host/int8_linear.cpp
  kernels/host/f32_linear.cpp
  kernels/host/f32_matmul.cpp
  kernels/host/f32_norm.cpp
  kernels/host/f32_activation.cpp
  kernels/host/f32_rope.cpp
  kernels/host/hyper_connection.cpp
  kernels/host/moe_routing.cpp
  kernels/host/qsa_indexer.cpp
  kernels/host/gated_delta_f32.cpp
  kernels/host/attention_f16kv.cpp
  kernels/host/ngram_embedding.cpp
  kernels/host/row_gather.cpp
  kernels/host/kv_q4_0.cpp)
target_link_libraries(cookillm_kernels PUBLIC cookillm_core PRIVATE cookillm_ggml cookillm_warnings)
if(COOKILLM_ENABLE_CUDA)
  target_sources(cookillm_kernels PRIVATE
    kernels/cuda/dequant_int4.cu
    kernels/cuda/ggml_dequant.cu
    kernels/cuda/ggml_matvec.cu
    kernels/cuda/ggml_matmul.cu
    kernels/cuda/iq1_m_experts.cu
    kernels/cuda/int4_linear.cu
    kernels/cuda/embedding.cu
    kernels/cuda/norm.cu
    kernels/cuda/rope.cu
    kernels/cuda/elementwise.cu
    kernels/cuda/attention.cu
    kernels/cuda/dense_linear.cu
    kernels/cuda/gated_delta.cu
    kernels/cuda/int8_linear.cu
    kernels/cuda/f32_linear.cu
    kernels/cuda/f32_matmul.cu
    kernels/cuda/f32_norm.cu
    kernels/cuda/f32_norm_rope.cu
    kernels/cuda/f32_activation.cu
    kernels/cuda/f32_rope.cu
    kernels/cuda/hyper_connection.cu
    kernels/cuda/moe_routing.cu
    kernels/cuda/qsa_indexer.cu
    kernels/cuda/gated_delta_f32.cu
    kernels/cuda/gated_delta_chunked.cu
    kernels/cuda/attention_f16kv.cu
    kernels/cuda/attention_prefill_ggml.cu
    kernels/cuda/attention_prefill_f16kv.cu
    kernels/cuda/ngram_embedding.cu
    kernels/cuda/row_gather.cu
    kernels/cuda/kv_q4_0.cu
    kernels/cuda/marlin/marlin_gemm.cu
    kernels/cuda/marlin/marlin_repack.cu
    kernels/cuda/marlin/marlin_kernels_m1.cu
    kernels/cuda/marlin/marlin_kernels_m2.cu
    kernels/cuda/marlin/marlin_kernels_m3.cu
    kernels/cuda/marlin/marlin_kernels_m4.cu)
  target_link_libraries(cookillm_kernels PUBLIC cookillm_core_cuda PRIVATE cookillm_marlin
                                                                          cookillm_ggml_cuda)
  # The ported llama.cpp matrix-vector kernels, the SwiGLU after llama.cpp's matrix kernels and the
  # inputs of its chunked gated delta rule round as llama.cpp's build does, which compiles its CUDA
  # code with -use_fast_math (approximate division and math functions, subnormals flushed to zero).
  set_source_files_properties(kernels/cuda/ggml_matvec.cu kernels/cuda/ggml_matmul.cu
                              kernels/cuda/gated_delta_chunked.cu
                              PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math>")
endif()

# Model-level pieces: moving checkpoint tensors onto a backend and the blocks of a layer.
add_library(cookillm_model STATIC
  model/weights.cpp
  model/mlp.cpp
  model/full_attention.cpp
  model/gated_deltanet.cpp
  model/decoder_layer.cpp
  model/model.cpp)
target_link_libraries(cookillm_model
  PUBLIC cookillm_core cookillm_io cookillm_kernels
  PRIVATE cookillm_warnings)

# Qwen4 (qwen4exp) from a GGUF checkpoint, in float32 activations.
add_library(cookillm_qwen4 STATIC
  model/qwen4/config.cpp
  model/qwen4/linear.cpp
  model/qwen4/state.cpp
  model/qwen4/hyper_connection.cpp
  model/qwen4/deltanet.cpp
  model/qwen4/attention.cpp
  model/qwen4/moe.cpp
  model/qwen4/ngram.cpp
  model/qwen4/step.cpp
  model/qwen4/model.cpp
  model/qwen4/mtp.cpp)
target_link_libraries(cookillm_qwen4
  PUBLIC cookillm_core cookillm_io cookillm_kernels
  PRIVATE cookillm_warnings)

# Host bookkeeping, sampling and generation over a loaded model.
add_library(cookillm_runtime STATIC
  runtime/sequences.cpp
  runtime/sampler.cpp
  runtime/batch_scheduler.cpp
  runtime/logprobs.cpp
  runtime/generator.cpp
  runtime/qwen4_session.cpp
  runtime/qwen4_drafts.cpp
  runtime/step_tokens.cpp)
target_link_libraries(cookillm_runtime
  PUBLIC cookillm_model cookillm_qwen4
  PRIVATE cookillm_warnings)
