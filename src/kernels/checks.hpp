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

// Like check_matrix, but the rows may be spaced apart: only the elements within a row must be
// adjacent (stride 1). For views of one part of a wider matrix, such as one head of a projection.
Status check_rows(const Backend& backend, const TensorView& view, const char* kernel,
                  const char* name, DType dtype);

// Ok when `view` is on the backend's device, has `dtype` and `rank`, and holds the values of its
// last dimension adjacent (stride 1). The other dimensions may have any strides, for views of one
// part of a wider tensor such as some heads of a projection.
Status check_strided_rows(const Backend& backend, const TensorView& view, const char* kernel,
                          const char* name, DType dtype, int rank);

// Ok when `view` is on the backend's device, has `dtype` and `rank` and is contiguous.
Status check_tensor(const Backend& backend, const TensorView& view, const char* kernel,
                    const char* name, DType dtype, int rank);

// kInvalidArgument for a kernel with no implementation for the backend's device in this build.
Status unsupported(const char* kernel, const Backend& backend);

// Ok when `view` has exactly `expected` as its shape.
Status check_shape(const TensorView& view, const Dims& expected, const char* kernel,
                   const char* name);

} // namespace cookillm::kernel_checks
