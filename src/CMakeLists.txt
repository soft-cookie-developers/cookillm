# Host-only core: no CUDA headers or runtime, so tests link it without a GPU toolchain dependency.
add_library(cookillm_core STATIC
  core/status.cpp
  core/device.cpp
  core/dtype.cpp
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

# The CUDA backend: error checks, the cudaMalloc allocator, streams, the backend class and build
# info.
if(COOKILLM_ENABLE_CUDA)
  add_library(cookillm_core_cuda STATIC
    core/cuda_check.cpp
    core/cuda_allocator.cpp
    core/stream.cpp
    core/cuda_backend.cpp
    core/cuda_build_info.cu)
  target_link_libraries(cookillm_core_cuda
    PUBLIC cookillm_core CUDA::cudart
    PRIVATE cookillm_warnings)
endif()

# Model files: config.json, safetensors shards and their index.
add_library(cookillm_io STATIC
  io/json_file.cpp
  io/mapped_file.cpp
  io/safetensors.cpp
  io/checkpoint.cpp
  io/model_config.cpp)
target_link_libraries(cookillm_io
  PUBLIC cookillm_core cookillm_json
  PRIVATE cookillm_warnings)

# Kernels: backend-neutral entry points that check arguments and dispatch, host implementations,
# and CUDA implementations when that backend is built.
add_library(cookillm_kernels STATIC
  kernels/dequant.cpp
  kernels/host/dequant_int4.cpp)
target_link_libraries(cookillm_kernels PUBLIC cookillm_core PRIVATE cookillm_warnings)
if(COOKILLM_ENABLE_CUDA)
  target_sources(cookillm_kernels PRIVATE kernels/cuda/dequant_int4.cu)
  target_link_libraries(cookillm_kernels PUBLIC cookillm_core_cuda)
endif()

# Model-level pieces: moving checkpoint tensors onto a backend.
add_library(cookillm_model STATIC model/weights.cpp)
target_link_libraries(cookillm_model
  PUBLIC cookillm_core cookillm_io
  PRIVATE cookillm_warnings)
