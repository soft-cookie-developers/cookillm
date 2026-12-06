#include "core/cuda_check.hpp"
#include "kernels/cuda/elementwise.hpp"

#include <cstdint>

#include <cuda_bf16.h>

namespace cookillm::cuda {
namespace {

constexpr int kThreads = 256;

// Each element is read before it is written by the same thread, so out may alias an input.
__global__ void silu_mul_kernel(__nv_bfloat16* out, const __nv_bfloat16* gate,
                                const __nv_bfloat16* up, std::int64_t count) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    const float z = __bfloat162float(gate[i]);
    const float silu = __fdiv_rn(z, 1.0f + expf(-z));
    out[i] = __float2bfloat16_rn(__fmul_rn(silu, __bfloat162float(up[i])));
  }
}

__global__ void sigmoid_gate_mul_kernel(__nv_bfloat16* out, const __nv_bfloat16* x,
                                        const __nv_bfloat16* gate, std::int64_t gate_stride,
                                        std::int64_t cols, std::int64_t count) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    const float z = __bfloat162float(gate[(i / cols) * gate_stride + i % cols]);
    const float sigmoid = __bfloat162float(__float2bfloat16_rn(__fdiv_rn(1.0f, 1.0f + expf(-z))));
    out[i] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(x[i]), sigmoid));
  }
}

__global__ void add_kernel(__nv_bfloat16* out, const __nv_bfloat16* a, const __nv_bfloat16* b,
                           std::int64_t count) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    out[i] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(a[i]), __bfloat162float(b[i])));
  }
}

// Enough blocks to fill the GPU; the grid-stride loops cover the rest.
unsigned blocks_for(std::int64_t count) {
  const std::int64_t wanted = (count + kThreads - 1) / kThreads;
  return static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
}

} // namespace

Status silu_mul(CudaBackend& backend, const TensorView& out, const TensorView& gate,
                const TensorView& up) {
  const std::int64_t count = out.numel();
  if (count == 0) {
    return Status::ok();
  }
  silu_mul_kernel<<<blocks_for(count), kThreads, 0, backend.stream()>>>(
      static_cast<__nv_bfloat16*>(out.data()), static_cast<const __nv_bfloat16*>(gate.data()),
      static_cast<const __nv_bfloat16*>(up.data()), count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status sigmoid_gate_mul(CudaBackend& backend, const TensorView& out, const TensorView& x,
                        const TensorView& gate) {
  const std::int64_t count = out.numel();
  if (count == 0) {
    return Status::ok();
  }
  sigmoid_gate_mul_kernel<<<blocks_for(count), kThreads, 0, backend.stream()>>>(
      static_cast<__nv_bfloat16*>(out.data()), static_cast<const __nv_bfloat16*>(x.data()),
      static_cast<const __nv_bfloat16*>(gate.data()), gate.strides()[0], out.shape()[1], count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status add(CudaBackend& backend, const TensorView& out, const TensorView& a, const TensorView& b) {
  const std::int64_t count = out.numel();
  if (count == 0) {
    return Status::ok();
  }
  add_kernel<<<blocks_for(count), kThreads, 0, backend.stream()>>>(
      static_cast<__nv_bfloat16*>(out.data()), static_cast<const __nv_bfloat16*>(a.data()),
      static_cast<const __nv_bfloat16*>(b.data()), count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
