# Marlin headers from vLLM. SYSTEM, so the vendored code is not held to this project's warning
# flags; the shim stands in for the PyTorch header scalar_type.hpp includes.
add_library(cookillm_marlin INTERFACE)
target_include_directories(cookillm_marlin SYSTEM INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/shim)
# The two nvcc options vLLM builds this code with:
# --expt-relaxed-constexpr: the kernels call constexpr host functions (div_ceil, ScalarType::id)
#   from device code; vLLM gets the flag from PyTorch's standard nvcc flags.
# -static-global-template-stub=false: kernel template instantiations live in their own files and
#   are launched from another one, which needs their host stubs to have external linkage. nvcc 12.8
#   and newer make them static by default; vLLM turns that off for its Marlin kernel files.
target_compile_options(cookillm_marlin INTERFACE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  $<$<COMPILE_LANGUAGE:CUDA>:-static-global-template-stub=false>)
