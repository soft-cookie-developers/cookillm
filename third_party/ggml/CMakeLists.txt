# llama.cpp's MMQ kernels, its chunked gated delta rule, and the helpers they launch with, from the
# unmodified ggml-cuda sources in upstream/. shim/ supplies the runtime functions llama.cpp defines
# in files that are not vendored (see README.md). Built as llama.cpp builds them: C++17,
# -use_fast_math and -extended-lambda, for the architectures of this build. SYSTEM, so the vendored
# code is not held to this project's warning flags. Every block type's MMQ instance is built, as
# mmq.cu dispatches to all of them.
add_library(cookillm_ggml_cuda STATIC
  upstream/src/ggml-cuda/gated-delta-net-mma.cu
  upstream/src/ggml-cuda/mmid.cu
  upstream/src/ggml-cuda/mmq.cu
  upstream/src/ggml-cuda/mmq-few.cu
  upstream/src/ggml-cuda/quantize.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-iq1_s.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-iq2_s.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-iq2_xs.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-iq2_xxs.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-iq3_s.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-iq3_xxs.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-iq4_nl.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-iq4_xs.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-mxfp4.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-nvfp4.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-q1_0.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-q2_0.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-q2_k.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-q3_k.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-q4_0.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-q4_1.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-q4_k.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-q5_0.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-q5_1.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-q5_k.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-q6_k.cu
  upstream/src/ggml-cuda/template-instances/mmq-instance-q8_0.cu
  shim/ggml_runtime.cu
  shim/ggml_cuda_runtime.cu)
target_include_directories(cookillm_ggml_cuda SYSTEM PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/upstream/include
  ${CMAKE_CURRENT_SOURCE_DIR}/upstream/src
  ${CMAKE_CURRENT_SOURCE_DIR}/upstream/src/ggml-cuda
  ${CMAKE_CURRENT_SOURCE_DIR}/shim)
# common.cuh calls cuBLAS and the driver API in its error helpers.
target_link_libraries(cookillm_ggml_cuda PUBLIC CUDA::cudart CUDA::cublas CUDA::cuda_driver)
set_target_properties(cookillm_ggml_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
target_compile_options(cookillm_ggml_cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math>
  $<$<COMPILE_LANGUAGE:CUDA>:-extended-lambda>)
