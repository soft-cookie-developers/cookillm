#pragma once

// What the host side of this binary was compiled with, for logs and bench records.

#include <string>

namespace cookillm {

// For example "gcc 16.2.1" or "clang 17.0.0".
std::string host_build_info();

} // namespace cookillm
