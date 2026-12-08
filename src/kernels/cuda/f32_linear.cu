#include "core/cuda_check.hpp"
#include "kernels/cuda/f32_linear.hpp"
#include "kernels/cuda/launch.hpp"
#include "kernels/f32_linear.hpp"

#include <cstdint>

#include <cuda_bf16.h>

namespace cookillm::cuda {
namespace {

constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;

// VEC adjacent weights of a row, widened to float32: from one 16-byte load when VEC fills it, else
// a single value.
template <typename W, int VEC> struct LoadWeights;

template <> struct LoadWeights<float, 1> {
  __device__ static void run(const float* w, float* out) { out[0] = w[0]; }
};
template <> struct LoadWeights<__nv_bfloat16, 1> {
  __device__ static void run(const __nv_bfloat16* w, float* out) {
    out[0] = __bfloat162float(w[0]);
  }
};
template <> struct LoadWeights<float, 4> {
  __device__ static void run(const float* w, float* out) {
    const float4 v = *reinterpret_cast<const float4*>(w);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  }
};
template <> struct LoadWeights<__nv_bfloat16, 8> {
  __device__ static void run(const __nv_bfloat16* w, float* out) {
    const uint4 v = *reinterpret_cast<const uint4*>(w);
    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(pairs[i]);
      out[2 * i] = f.x;
      out[2 * i + 1] = f.y;
    }
  }
};

// VEC adjacent activations, in 16-byte loads when VEC is a multiple of 4.
template <int VEC> __device__ inline void load_in(const float* x, float* out) {
  if constexpr (VEC == 1) {
    out[0] = x[0];
  } else {
#pragma unroll
    for (int i = 0; i < VEC; i += 4) {
      const float4 v = *reinterpret_cast<const float4*>(x + i);
      out[i] = v.x;
      out[i + 1] = v.y;
      out[i + 2] = v.z;
      out[i + 3] = v.w;
    }
  }
}

// ROW_WARPS warps share each weight row, every lane taking VEC adjacent columns at a time, so a
// block covers kWarps / ROW_WARPS rows. A row is read once for all N activation rows. The partial
// sums meet through warp shuffles, then through shared memory across the warps of a row. N is a
// template parameter so the sums stay in registers.
template <typename W, int N, int VEC, int ROW_WARPS>
__global__ void __launch_bounds__(kThreads)
    f32_linear_kernel(float* __restrict__ out, const float* __restrict__ in,
                      const W* __restrict__ weight, std::int64_t rows, std::int64_t cols) {
  constexpr int kRowsPerBlock = kWarps / ROW_WARPS;
  const int warp = static_cast<int>(threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int part = warp % ROW_WARPS;
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * kRowsPerBlock + warp / ROW_WARPS;

  float sums[N] = {};
  if (row < rows) {
    const W* w = weight + row * cols;
    constexpr int kStride = 32 * ROW_WARPS * VEC;
    for (std::int64_t c = static_cast<std::int64_t>(part * 32 + lane) * VEC; c < cols;
         c += kStride) {
      float wc[VEC];
      LoadWeights<W, VEC>::run(w + c, wc);
#pragma unroll
      for (int t = 0; t < N; ++t) {
        float x[VEC];
        load_in<VEC>(in + t * cols + c, x);
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          sums[t] += wc[i] * x[i];
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < N; ++t) {
    for (int offset = 16; offset > 0; offset /= 2) {
      sums[t] += __shfl_xor_sync(0xffffffffu, sums[t], offset);
    }
  }
  if constexpr (ROW_WARPS == 1) {
    if (row < rows && lane == 0) {
#pragma unroll
      for (int t = 0; t < N; ++t) {
        out[t * rows + row] = sums[t];
      }
    }
  } else {
    __shared__ float partial[kWarps][N];
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < N; ++t) {
        partial[warp][t] = sums[t];
      }
    }
    __syncthreads();
    if (row < rows && part == 0 && lane < N) {
      float s = 0.0f;
      for (int p = 0; p < ROW_WARPS; ++p) {
        s += partial[warp + p][lane];
      }
      out[lane * rows + row] = s;
    }
  }
}

template <typename W, int N, int VEC, int ROW_WARPS>
Status launch(CudaBackend& backend, float* out, const float* in, const W* weight, std::int64_t rows,
              std::int64_t cols) {
  constexpr int kRowsPerBlock = kWarps / ROW_WARPS;
  const std::int64_t blocks = (rows + kRowsPerBlock - 1) / kRowsPerBlock;
  COOKILLM_RETURN_IF_ERROR(check_grid_x(blocks));
  f32_linear_kernel<W, N, VEC, ROW_WARPS>
      <<<static_cast<unsigned>(blocks), kThreads, 0, backend.stream()>>>(out, in, weight, rows,
                                                                         cols);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

bool aligned16(const void* p) {
  return reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
}

// 16-byte loads when every row of the weight and of the activations starts on 16 bytes, and all
// warps of a block on one row when a single warp would make more than four passes over it, so a
// product with few long rows (a router of 256 rows over 2048 columns) still fills the GPU.
template <typename W, int N>
Status dispatch(CudaBackend& backend, float* out, const float* in, const W* weight,
                std::int64_t rows, std::int64_t cols) {
  constexpr int kVec = 16 / static_cast<int>(sizeof(W));
  const bool vector = cols % kVec == 0 && cols % 4 == 0 && aligned16(weight) && aligned16(in);
  if (!vector) {
    return launch<W, N, 1, 1>(backend, out, in, weight, rows, cols);
  }
  if (cols > 4 * 32 * kVec) {
    return launch<W, N, kVec, kWarps>(backend, out, in, weight, rows, cols);
  }
  return launch<W, N, kVec, 1>(backend, out, in, weight, rows, cols);
}

template <typename W>
Status dispatch_n(CudaBackend& backend, float* out, const float* in, const W* weight,
                  std::int64_t rows, std::int64_t cols, std::int64_t n) {
  static_assert(kF32LinearMaxCols == 8, "dispatch_n covers 1 to 8 activation rows");
  switch (n) {
  case 1:
    return dispatch<W, 1>(backend, out, in, weight, rows, cols);
  case 2:
    return dispatch<W, 2>(backend, out, in, weight, rows, cols);
  case 3:
    return dispatch<W, 3>(backend, out, in, weight, rows, cols);
  case 4:
    return dispatch<W, 4>(backend, out, in, weight, rows, cols);
  case 5:
    return dispatch<W, 5>(backend, out, in, weight, rows, cols);
  case 6:
    return dispatch<W, 6>(backend, out, in, weight, rows, cols);
  case 7:
    return dispatch<W, 7>(backend, out, in, weight, rows, cols);
  default:
    return dispatch<W, 8>(backend, out, in, weight, rows, cols);
  }
}

} // namespace

Status f32_linear(CudaBackend& backend, const TensorView& out, const TensorView& in,
                  const TensorView& weight) {
  const std::int64_t n = in.shape()[0];
  const std::int64_t rows = weight.shape()[0];
  const std::int64_t cols = weight.shape()[1];
  if (n == 0 || rows == 0) {
    return Status::ok();
  }
  float* const o = static_cast<float*>(out.data());
  const float* const x = static_cast<const float*>(in.data());
  if (weight.dtype() == DType::kBF16) {
    return dispatch_n(backend, o, x, static_cast<const __nv_bfloat16*>(weight.data()), rows, cols,
                      n);
  }
  return dispatch_n(backend, o, x, static_cast<const float*>(weight.data()), rows, cols, n);
}

} // namespace cookillm::cuda
