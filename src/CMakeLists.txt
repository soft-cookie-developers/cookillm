# Host-only core: no CUDA headers or runtime, so tests link it without a GPU toolchain dependency.
add_library(cookillm_core STATIC
  core/status.cpp
  core/dtype.cpp
  core/tensor_view.cpp
  core/allocator.cpp
  core/device_buffer.cpp
  core/device_arena.cpp)
target_include_directories(cookillm_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(cookillm_core PRIVATE cookillm_warnings)

# CUDA runtime pieces of core: error checks, the cudaMalloc allocator, streams, build info.
add_library(cookillm_core_cuda STATIC
  core/cuda_check.cpp
  core/cuda_allocator.cpp
  core/stream.cpp
  core/build_info.cu)
target_link_libraries(cookillm_core_cuda
  PUBLIC cookillm_core CUDA::cudart
  PRIVATE cookillm_warnings)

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
