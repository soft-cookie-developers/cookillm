#include "kernels/host/row_gather.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace cookillm::host {

void gather_rows_f32(const TensorView& out, const TensorView& in, const TensorView& rows) {
  const std::int64_t n = in.shape()[0];
  const std::int64_t width = in.shape()[1];
  const auto* row = static_cast<const std::int32_t*>(rows.data());
  const auto* x = static_cast<const float*>(in.data());
  auto* y = static_cast<float*>(out.data());
  for (std::int64_t i = 0; i < rows.shape()[0]; ++i) {
    float* to = y + i * width;
    if (row[i] < 0 || row[i] >= n) {
      std::fill_n(to, width, std::numeric_limits<float>::quiet_NaN());
    } else {
      std::copy_n(x + row[i] * width, width, to);
    }
  }
}

} // namespace cookillm::host
