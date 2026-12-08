// CUDA dequantization of ggml block formats to float. The per-type device functions and their
// launch shapes are ported from ggml/src/ggml-cuda/dequantize.cuh and convert.cu of llama.cpp
// (commit 7c02357), copyright the ggml authors, MIT License (see third_party/ggml/LICENSE), with
// the output fixed to float. Q4_K and Q5_K compute d * q - m as one fused multiply-add, written out
// with __fmaf_rn: llama.cpp's build contracts those lines to FFMA (checked in the SASS of its
// libggml-cuda.so), and writing it explicitly keeps our result from depending on nvcc's choice.
// Each CUDA block expands one 256-element super-block; a row of blocks in the tensor is a run of
// whole super-blocks, so the tensor is converted as one flat run.

#include "core/cuda_check.hpp"
#include "kernels/cuda/ggml/ggml_common.cuh"
#include "kernels/cuda/ggml_dequant.hpp"
#include "kernels/cuda/launch.hpp"

#include <cstdint>

namespace cookillm::cuda {
namespace {

using ggml::get_scale_min_k4;

__global__ void dequantize_q8_0(const block_q8_0* __restrict__ x, float* __restrict__ y,
                                std::int64_t k) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= k) {
    return;
  }
  const block_q8_0& b = x[i / QK8_0];
  y[i] = b.qs[i % QK8_0] * static_cast<float>(b.d);
}

// 32 threads.
__global__ void dequantize_q4_K(const block_q4_K* __restrict__ x, float* __restrict__ yy) {
  const std::int64_t ib = blockIdx.x;
  const int tid = threadIdx.x;
  const int il = tid / 8;
  const int ir = tid % 8;
  const int is = 2 * il;
  constexpr int n = 4;
  float* y = yy + ib * QK_K + 64 * il + n * ir;
  const float dall = __low2half(x[ib].dm);
  const float dmin = __high2half(x[ib].dm);
  const std::uint8_t* q = x[ib].qs + 32 * il + n * ir;
  std::uint8_t sc, m;
  get_scale_min_k4(is + 0, x[ib].scales, sc, m);
  const float d1 = dall * sc;
  const float m1 = dmin * m;
  get_scale_min_k4(is + 1, x[ib].scales, sc, m);
  const float d2 = dall * sc;
  const float m2 = dmin * m;
  for (int l = 0; l < n; ++l) {
    y[l + 0] = __fmaf_rn(d1, q[l] & 0xF, -m1);
    y[l + 32] = __fmaf_rn(d2, q[l] >> 4, -m2);
  }
}

// 64 threads.
__global__ void dequantize_q5_K(const block_q5_K* __restrict__ x, float* __restrict__ yy) {
  const std::int64_t ib = blockIdx.x;
  const int tid = threadIdx.x;
  const int il = tid / 16;
  const int ir = tid % 16;
  const int is = 2 * il;
  float* y = yy + ib * QK_K + 64 * il + 2 * ir;
  const float dall = __low2half(x[ib].dm);
  const float dmin = __high2half(x[ib].dm);
  const std::uint8_t* ql = x[ib].qs + 32 * il + 2 * ir;
  const std::uint8_t* qh = x[ib].qh + 2 * ir;
  std::uint8_t sc, m;
  get_scale_min_k4(is + 0, x[ib].scales, sc, m);
  const float d1 = dall * sc;
  const float m1 = dmin * m;
  get_scale_min_k4(is + 1, x[ib].scales, sc, m);
  const float d2 = dall * sc;
  const float m2 = dmin * m;
  std::uint8_t hm = 1 << (2 * il);
  y[0] = __fmaf_rn(d1, (ql[0] & 0xF) + (qh[0] & hm ? 16 : 0), -m1);
  y[1] = __fmaf_rn(d1, (ql[1] & 0xF) + (qh[1] & hm ? 16 : 0), -m1);
  hm <<= 1;
  y[32] = __fmaf_rn(d2, (ql[0] >> 4) + (qh[0] & hm ? 16 : 0), -m2);
  y[33] = __fmaf_rn(d2, (ql[1] >> 4) + (qh[1] & hm ? 16 : 0), -m2);
}

// 64 threads.
__global__ void dequantize_q6_K(const block_q6_K* __restrict__ x, float* __restrict__ yy) {
  const std::int64_t ib = blockIdx.x;
  const int tid = threadIdx.x;
  const int ip = tid / 32;
  const int il = tid - 32 * ip;
  const int is = 8 * ip + il / 16;
  float* y = yy + ib * QK_K + 128 * ip + il;
  const float d = x[ib].d;
  const std::uint8_t* ql = x[ib].ql + 64 * ip + il;
  const std::uint8_t qh = x[ib].qh[32 * ip + il];
  const std::int8_t* sc = x[ib].scales + is;
  y[0] = d * sc[0] * (static_cast<std::int8_t>((ql[0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32);
  y[32] = d * sc[2] * (static_cast<std::int8_t>((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32);
  y[64] = d * sc[4] * (static_cast<std::int8_t>((ql[0] >> 4) | (((qh >> 4) & 3) << 4)) - 32);
  y[96] = d * sc[6] * (static_cast<std::int8_t>((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32);
}

// The i-quants all use 32 threads: thread (ib, il) writes 8 values of 32-value sub-block ib.

__global__ void dequantize_iq2_xxs(const block_iq2_xxs* __restrict__ x, float* __restrict__ yy) {
  const std::int64_t ibs = blockIdx.x;
  const int il = threadIdx.x / 8;
  const int ib = threadIdx.x % 8;
  float* y = yy + ibs * QK_K + 32 * ib + 8 * il;
  const std::uint16_t* q2 = x[ibs].qs + 4 * ib;
  const auto* aux8 = reinterpret_cast<const std::uint8_t*>(q2);
  const auto* grid = reinterpret_cast<const std::uint8_t*>(iq2xxs_grid + aux8[il]);
  const std::uint32_t aux32 = q2[2] | (q2[3] << 16);
  const float d = static_cast<float>(x[ibs].d) * (0.5f + (aux32 >> 28)) * 0.25f;
  const std::uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
  for (int j = 0; j < 8; ++j) {
    y[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
  }
}

__global__ void dequantize_iq2_xs(const block_iq2_xs* __restrict__ x, float* __restrict__ yy) {
  const std::int64_t ibs = blockIdx.x;
  const int il = threadIdx.x / 8;
  const int ib = threadIdx.x % 8;
  float* y = yy + ibs * QK_K + 32 * ib + 8 * il;
  const std::uint16_t* q2 = x[ibs].qs + 4 * ib;
  const auto* grid = reinterpret_cast<const std::uint8_t*>(iq2xs_grid + (q2[il] & 511));
  const float d =
      static_cast<float>(x[ibs].d) * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
  const std::uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
  for (int j = 0; j < 8; ++j) {
    y[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
  }
}

__global__ void dequantize_iq2_s(const block_iq2_s* __restrict__ x, float* __restrict__ yy) {
  const std::int64_t ibs = blockIdx.x;
  const int il = threadIdx.x / 8;
  const int ib = threadIdx.x % 8;
  float* y = yy + ibs * QK_K + 32 * ib + 8 * il;
  const auto* grid = reinterpret_cast<const std::uint8_t*>(
      iq2s_grid + (x[ibs].qs[4 * ib + il] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 0x300)));
  const float d =
      static_cast<float>(x[ibs].d) * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
  const std::uint8_t signs = x[ibs].qs[QK_K / 8 + 4 * ib + il];
  for (int j = 0; j < 8; ++j) {
    y[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
  }
}

__global__ void dequantize_iq3_xxs(const block_iq3_xxs* __restrict__ x, float* __restrict__ yy) {
  const std::int64_t ibs = blockIdx.x;
  const int il = threadIdx.x / 8;
  const int ib = threadIdx.x % 8;
  float* y = yy + ibs * QK_K + 32 * ib + 8 * il;
  const std::uint8_t* q3 = x[ibs].qs + 8 * ib;
  const auto* gas = reinterpret_cast<const std::uint16_t*>(x[ibs].qs + QK_K / 4) + 2 * ib;
  const auto* grid1 = reinterpret_cast<const std::uint8_t*>(iq3xxs_grid + q3[2 * il + 0]);
  const auto* grid2 = reinterpret_cast<const std::uint8_t*>(iq3xxs_grid + q3[2 * il + 1]);
  const std::uint32_t aux32 = gas[0] | (gas[1] << 16);
  const float d = static_cast<float>(x[ibs].d) * (0.5f + (aux32 >> 28)) * 0.5f;
  const std::uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
  for (int j = 0; j < 4; ++j) {
    y[j + 0] = d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
    y[j + 4] = d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
  }
}

__global__ void dequantize_iq3_s(const block_iq3_s* __restrict__ x, float* __restrict__ yy) {
  const std::int64_t ibs = blockIdx.x;
  const int il = threadIdx.x / 8;
  const int ib = threadIdx.x % 8;
  float* y = yy + ibs * QK_K + 32 * ib + 8 * il;
  const std::uint8_t* qs = x[ibs].qs + 8 * ib;
  const auto* grid1 = reinterpret_cast<const std::uint8_t*>(
      iq3s_grid + (qs[2 * il + 0] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 256)));
  const auto* grid2 = reinterpret_cast<const std::uint8_t*>(
      iq3s_grid + (qs[2 * il + 1] | ((x[ibs].qh[ib] << (7 - 2 * il)) & 256)));
  const float d =
      static_cast<float>(x[ibs].d) * (1 + 2 * ((x[ibs].scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
  const std::uint8_t signs = x[ibs].signs[4 * ib + il];
  for (int j = 0; j < 4; ++j) {
    y[j + 0] = d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
    y[j + 4] = d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
  }
}

__global__ void dequantize_iq1_m(const block_iq1_m* __restrict__ x, float* __restrict__ yy) {
  const std::int64_t ibs = blockIdx.x;
  const int il = threadIdx.x / 8;
  const int ib = threadIdx.x % 8;
  float* y = yy + ibs * QK_K + 32 * ib + 8 * il;
  const auto* sc = reinterpret_cast<const std::uint16_t*>(x[ibs].scales);
  iq1m_scale_t scale;
  scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
  const int ib16 = 2 * ib + il / 2;
  const float d =
      static_cast<float>(scale.f16) * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
  const float delta =
      x[ibs].qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
  std::uint32_t grid32[2];
  const auto* q = reinterpret_cast<const std::int8_t*>(grid32);
  grid32[0] = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] |
                            (((x[ibs].qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
  grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
  grid32[0] &= 0x0f0f0f0f;
  for (int j = 0; j < 8; ++j) {
    y[j] = d * (q[j] + delta);
  }
}

__global__ void dequantize_iq4_xs(const block_iq4_xs* __restrict__ x, float* __restrict__ yy) {
  const std::int64_t ibs = blockIdx.x;
  const int il = threadIdx.x / 8;
  const int ib = threadIdx.x % 8;
  float* y = yy + ibs * QK_K + 32 * ib + 4 * il;
  const std::uint8_t* q4 = x[ibs].qs + 16 * ib + 4 * il;
  const float d =
      static_cast<float>(x[ibs].d) * ((((x[ibs].scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) |
                                       (((x[ibs].scales_h >> 2 * ib) & 3) << 4)) -
                                      32);
  for (int j = 0; j < 4; ++j) {
    y[j + 0] = d * kvalues_iq4nl[q4[j] & 0xf];
    y[j + 16] = d * kvalues_iq4nl[q4[j] >> 4];
  }
}

template <typename Block>
Status launch_super_blocks(void (*kernel)(const Block*, float*), int threads, const TensorView& out,
                           const TensorView& blocks, cudaStream_t stream) {
  const std::int64_t super_blocks = out.shape()[0] * out.shape()[1] / QK_K;
  COOKILLM_RETURN_IF_ERROR(check_grid_x(super_blocks));
  kernel<<<static_cast<unsigned>(super_blocks), threads, 0, stream>>>(
      static_cast<const Block*>(blocks.data()), static_cast<float*>(out.data()));
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace

Status dequantize_ggml(CudaBackend& backend, const TensorView& out, const TensorView& blocks,
                       GgmlType type) {
  const std::int64_t k = out.shape()[0] * out.shape()[1];
  if (k == 0) {
    return Status::ok();
  }
  const cudaStream_t stream = backend.stream();
  switch (type) {
  case GgmlType::kQ8_0: {
    constexpr int kThreads = 256;
    const std::int64_t grid = (k + kThreads - 1) / kThreads;
    COOKILLM_RETURN_IF_ERROR(check_grid_x(grid));
    dequantize_q8_0<<<static_cast<unsigned>(grid), kThreads, 0, stream>>>(
        static_cast<const block_q8_0*>(blocks.data()), static_cast<float*>(out.data()), k);
    COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::ok();
  }
  case GgmlType::kQ4_K:
    return launch_super_blocks(dequantize_q4_K, 32, out, blocks, stream);
  case GgmlType::kQ5_K:
    return launch_super_blocks(dequantize_q5_K, 64, out, blocks, stream);
  case GgmlType::kQ6_K:
    return launch_super_blocks(dequantize_q6_K, 64, out, blocks, stream);
  case GgmlType::kIQ1_M:
    return launch_super_blocks(dequantize_iq1_m, 32, out, blocks, stream);
  case GgmlType::kIQ2_XXS:
    return launch_super_blocks(dequantize_iq2_xxs, 32, out, blocks, stream);
  case GgmlType::kIQ2_XS:
    return launch_super_blocks(dequantize_iq2_xs, 32, out, blocks, stream);
  case GgmlType::kIQ2_S:
    return launch_super_blocks(dequantize_iq2_s, 32, out, blocks, stream);
  case GgmlType::kIQ3_XXS:
    return launch_super_blocks(dequantize_iq3_xxs, 32, out, blocks, stream);
  case GgmlType::kIQ3_S:
    return launch_super_blocks(dequantize_iq3_s, 32, out, blocks, stream);
  case GgmlType::kIQ4_XS:
    return launch_super_blocks(dequantize_iq4_xs, 32, out, blocks, stream);
  default:
    break;
  }
  return Status(StatusCode::kInvalidArgument, "dequantize_ggml: no CUDA kernel for this type");
}

} // namespace cookillm::cuda
