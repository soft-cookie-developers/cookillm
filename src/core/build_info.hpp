#pragma once

// What the CUDA side of this binary was compiled with, for logs and bench records. Answered from
// compile-time macros in a .cu file, so it never touches the GPU.

#include <string>

namespace cookillm {

// For example "nvcc 13.5.37, host gcc 16.2.1".
std::string cuda_build_info();

} // namespace cookillm
