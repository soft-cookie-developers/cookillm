#include "core/cuda_check.hpp"
#include "kernels/cuda/launch.hpp"
#include "kernels/cuda/row_gather.hpp"

#include <cstdint>

namespace cookillm::cuda {
namespace {

// One block per row of out.
__global__ void gather_rows_f32_kernel(float* __restrict__ out, const float* __restrict__ in,
                                       const std::int32_t* rows, std::int64_t n,
                                       std::int64_t width) {
  const std::int64_t row = rows[blockIdx.x];
  float* to = out + static_cast<std::int64_t>(blockIdx.x) * width;
  const bool valid = row >= 0 && row < n;
  for (std::int64_t j = threadIdx.x; j < width; j += blockDim.x) {
    to[j] = valid ? in[row * width + j] : __int_as_float(0x7fc00000);
  }
}

} // namespace

Status gather_rows_f32(CudaBackend& backend, const TensorView& out, const TensorView& in,
                       const TensorView& rows) {
  const std::int64_t k = rows.shape()[0];
  if (k == 0) {
    return Status::ok();
  }
  COOKILLM_RETURN_IF_ERROR(check_grid_x(k));
  gather_rows_f32_kernel<<<static_cast<unsigned>(k), 256, 0, backend.stream()>>>(
      static_cast<float*>(out.data()), static_cast<const float*>(in.data()),
      static_cast<const std::int32_t*>(rows.data()), in.shape()[0], in.shape()[1]);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
