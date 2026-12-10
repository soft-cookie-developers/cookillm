#pragma once

// Taking some rows of a matrix, by index.

#include "core/backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

namespace cookillm {

// out[i] = in[rows[i]].
//
//   in    F32 [n, width], contiguous
//   rows  I32 [k], contiguous
//   out   F32 [k, width], contiguous
//
// A row for an index outside [0, n) is all NaN.
Status gather_rows_f32(Backend& backend, const TensorView& out, const TensorView& in,
                       const TensorView& rows);

} // namespace cookillm
