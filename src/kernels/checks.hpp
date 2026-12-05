#pragma once

// Argument checks shared by kernel entry points.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <string>

namespace cookillm::kernel_checks {

// kInvalidArgument with the message "<kernel>: <what>".
Status invalid(const char* kernel, const std::string& what);

// Ok when `view` is on the backend's device, has `dtype`, rank 2 and is contiguous. Otherwise
// kInvalidArgument naming the kernel and the argument.
Status check_matrix(const Backend& backend, const TensorView& view, const char* kernel,
                    const char* name, DType dtype);

// Ok when `view` has exactly `expected` as its shape.
Status check_shape(const TensorView& view, const Dims& expected, const char* kernel,
                   const char* name);

} // namespace cookillm::kernel_checks
