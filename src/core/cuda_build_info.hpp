#pragma once

// What the CUDA side of this binary was compiled with, for logs and bench records. Answered from
// compile-time macros in a .cu file, so it never touches the GPU.

#include <string>

namespace cookillm {

// nvcc and the host compiler it used, for example "nvcc 13.5.37 with gcc 16.2.1".
std::string cuda_build_info();

} // namespace cookillm
