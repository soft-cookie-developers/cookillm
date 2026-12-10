# llama.cpp's MMQ kernels, its chunked gated delta rule, its flash attention for an F16 cache, and
# the helpers they launch with, from the unmodified ggml-cuda sources in upstream/. shim/ supplies the runtime functions llama.cpp defines
# in files that are not vendored (see README.md). Built as llama.cpp builds them: C++17,
# -use_fast_math and -extended-lambda, for the architectures of this build. SYSTEM, so the vendored
# code is not held to this project's warning flags. Every block type's MMQ instance is built, as
# mmq.cu dispatches to all of them.
add_library(cookillm_ggml_cuda STATIC
  upstream/src/ggml-cuda/convert.cu
  upstream/src/ggml-cuda/fattn.cu
  upstream/src/ggml-cuda/fattn-tile.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_1-ncols2_16.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_1-ncols2_32.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_1-ncols2_8.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_16-ncols2_1.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_16-ncols2_2.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_16-ncols2_4.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_2-ncols2_16.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_2-ncols2_32.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_2-ncols2_4.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_2-ncols2_8.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_32-ncols2_1.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_32-ncols2_2.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_4-ncols2_16.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_4-ncols2_2.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_4-ncols2_4.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_4-ncols2_8.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_64-ncols2_1.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_8-ncols2_1.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_8-ncols2_2.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_8-ncols2_4.cu
  upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-ncols1_8-ncols2_8.cu
  upstream/src/ggml-cuda/template-instances/fattn-tile-instance-f16-f16-dkq112-dv112.cu
  upstream/src/ggml-cuda/template-instances/fattn-tile-instance-f16-f16-dkq128-dv128.cu
  upstream/src/ggml-cuda/template-instances/fattn-tile-instance-f16-f16-dkq192-dv128.cu
  upstream/src/ggml-cuda/template-instances/fattn-tile-instance-f16-f16-dkq256-dv256.cu
  upstream/src/ggml-cuda/template-instances/fattn-tile-instance-f16-f16-dkq320-dv256.cu
  upstream/src/ggml-cuda/template-instances/fattn-tile-instance-f16-f16-dkq40-dv40.cu
  upstream/src/ggml-cuda/template-instances/fattn-tile-instance-f16-f16-dkq512-dv512.cu
  upstream/src/ggml-cuda/template-instances/fattn-tile-instance-f16-f16-dkq576-dv512.cu
  upstream/src/ggml-cuda/template-instances/fattn-tile-instance-f16-f16-dkq64-dv64.cu
  upstream/src/ggml-cuda/template-instances/fattn-tile-instance-f16-f16-dkq72-dv72.cu
  upstream/src/ggml-cuda/template-instances/fattn-tile-instance-f16-f16-dkq80-dv80.cu
  upstream/src/ggml-cuda/template-instances/fattn-tile-instance-f16-f16-dkq96-dv96.cu
  upstream/src/ggml-cuda/template-instances/fattn-vec-instance-f16-f16.cu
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
target_link_libraries(cookillm_ggml_cuda PUBLIC CUDA::cudart CUDA::cublas CUDA::cuda_driver
  cookillm_ggml_abort)
set_target_properties(cookillm_ggml_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
# Which K and V type pairs fattn.cu's vector-kernel table may reach, as llama.cpp's
# GGML_CUDA_FA_QUANTS sets them. cookiLLM's cache is F16, so only that pair is on, and only its
# vector instance is vendored.
set(COOKILLM_GGML_FA_TYPES F16 BF16 F8_E4M3 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0)
foreach(k IN LISTS COOKILLM_GGML_FA_TYPES)
  foreach(v IN LISTS COOKILLM_GGML_FA_TYPES)
    if(k STREQUAL "F16" AND v STREQUAL "F16")
      target_compile_definitions(cookillm_ggml_cuda PRIVATE GGML_CUDA_FA_${k}_${v}=1)
    else()
      target_compile_definitions(cookillm_ggml_cuda PRIVATE GGML_CUDA_FA_${k}_${v}=0)
    endif()
  endforeach()
endforeach()
target_compile_definitions(cookillm_ggml_cuda PRIVATE GGML_CUDA_FA_QUANTS="f16-f16")
target_compile_options(cookillm_ggml_cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math>
  $<$<COMPILE_LANGUAGE:CUDA>:-extended-lambda>)
