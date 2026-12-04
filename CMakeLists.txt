cmake_minimum_required(VERSION 3.28)

project(cookillm VERSION 0.1.0 LANGUAGES CXX CUDA)

# nvcc 13.5 officially supports GCC up to 16 as its host compiler. Arch's cuda package removes the
# guard in host_config.h that enforces this, so it is enforced here: nvcc must use the same
# compiler as the C++ code, and that compiler must be GCC 16 or older.
if(NOT CMAKE_CUDA_HOST_COMPILER STREQUAL CMAKE_CXX_COMPILER)
  message(FATAL_ERROR "Set CMAKE_CUDA_HOST_COMPILER to the C++ compiler (${CMAKE_CXX_COMPILER}); "
                      "the presets do this.")
endif()
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 17)
  message(FATAL_ERROR "Use GCC 16 or older as the C++ and CUDA host compiler, found "
                      "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# No C++ modules here; skip the module dependency scan.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

find_package(CUDAToolkit 13.5 REQUIRED)

# Warnings apply to our own targets only, through this interface library.
add_library(cookillm_warnings INTERFACE)
target_compile_options(cookillm_warnings INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Werror>
  $<$<COMPILE_LANGUAGE:CUDA>:-Werror=all-warnings -Xcompiler=-Wall,-Wextra,-Werror>)

option(COOKILLM_SANITIZE "Build host code with AddressSanitizer and UBSan" OFF)
if(COOKILLM_SANITIZE)
  add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>
    $<$<COMPILE_LANGUAGE:CXX>:-fno-sanitize-recover=all>
    $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>)
  add_link_options(-fsanitize=address,undefined)
endif()

add_subdirectory(third_party)
add_subdirectory(src)
add_subdirectory(apps)

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
