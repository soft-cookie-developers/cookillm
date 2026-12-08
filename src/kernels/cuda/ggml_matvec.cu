// CUDA matrix-vector products over ggml block formats, and the q8_1 quantization of their
// activations. The kernels are ported from ggml/src/ggml-cuda/mmvq.cu and quantize.cu of llama.cpp
// (commit 7c02357), copyright the ggml authors, MIT License (see third_party/ggml/LICENSE), and the
// launch shapes are the ones mmvq.cu picks on compute capability 8.6 (its generic parameter table).
// This file is compiled with -use_fast_math, as llama.cpp's CUDA code is, so that every division,
// fused multiply-add and flush of subnormals happens as in llama.cpp's build and the results match
// its kernels bit for bit.
//
// Left out from llama.cpp: fused gates, biases and scales, the sample dimension, programmatic
// dependent launch, and the parameter tables of other GPUs. Changed: rows past the end of the
// matrix are neither read nor written. llama.cpp's kernels read whole blocks of rows and, for an
// expert product of one token, bound the writes by the size of the whole output, which is safe only
// when the row count is a multiple of the rows per CUDA block, as it is in real models.

#include "core/cuda_check.hpp"
#include "kernels/cuda/ggml/vecdotq.cuh"
#include "kernels/cuda/ggml_matvec.hpp"
#include "kernels/cuda/launch.hpp"

#include <cstdint>
#include <string>

namespace cookillm::cuda {
namespace {

using ggml::type_traits;

constexpr int kWarpSize = 32;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kQuantizeBlockSize = 256; // CUDA_QUANTIZE_BLOCK_SIZE

template <int width> __device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
  for (int offset = width / 2; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(kFullMask, x, offset, width);
  }
  return x;
}

template <int width> __device__ __forceinline__ float warp_reduce_max(float x) {
#pragma unroll
  for (int offset = width / 2; offset > 0; offset >>= 1) {
    x = fmaxf(x, __shfl_xor_sync(kFullMask, x, offset, width));
  }
  return x;
}

// One thread per value; each warp quantizes one block of 32. ncols is a multiple of 32.
__launch_bounds__(kQuantizeBlockSize, 1) __global__
    void quantize_q8_1(const float* __restrict__ x, block_q8_1* __restrict__ y,
                       const std::int64_t ncols) {
  const std::int64_t i0 = static_cast<std::int64_t>(blockDim.x) * blockIdx.x + threadIdx.x;
  if (i0 >= ncols) {
    return;
  }
  const std::int64_t i1 = blockIdx.y;
  const std::int64_t i_cont = i1 * ncols + i0;

  const std::int64_t ib = i_cont / QK8_1;  // block index
  const std::int64_t iqs = i_cont % QK8_1; // quant index

  const float xi = x[i_cont];
  float amax = fabsf(xi);

  amax = warp_reduce_max<QK8_1>(amax);

  const float d = amax / 127.0f;
  const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

  const int sum = __reduce_add_sync(kFullMask, static_cast<int>(q));

  y[ib].qs[iqs] = q;

  if (iqs > 0) {
    return;
  }

  y[ib].ds = make_half2(d, d * sum);
}

// Warps per CUDA block and rows per CUDA block, from calc_nwarps and calc_rows_per_block for the
// generic table.
constexpr int matvec_warps(int ncols_dst) {
  return ncols_dst <= 4 ? 4 : 2;
}

constexpr int matvec_rows_per_block(GgmlType type, int ncols_dst, bool small_k) {
  if (ncols_dst == 1) {
    if (small_k) {
      return matvec_warps(ncols_dst);
    }
    return type == GgmlType::kIQ1_M ? 2 : 1;
  }
  return 2;
}

// Rows of `nrows` weight rows times ncols_dst activation columns, or, with ids, one weight matrix
// per channel (blockIdx.y) chosen by ids against activation channel blockIdx.y % nchannels_y.
// Strides count blocks for x, q8_1 blocks for y and floats for dst.
template <GgmlType type, int ncols_dst, bool small_k>
__launch_bounds__(matvec_warps(ncols_dst) * kWarpSize, 1) __global__
    void mul_mat_vec_q(const void* __restrict__ vx, const void* __restrict__ vy,
                       const std::int32_t* __restrict__ ids, float* __restrict__ dst,
                       const std::uint32_t ncols_x, const std::uint32_t nrows_x,
                       const std::uint32_t nchannels_y, const std::uint32_t stride_row_x,
                       const std::uint32_t stride_col_y, const std::uint32_t stride_col_dst,
                       const std::uint32_t stride_channel_x, const std::uint32_t stride_channel_y,
                       const std::uint32_t stride_channel_dst) {
  using traits = type_traits<type>;
  constexpr int qk = traits::qk;
  constexpr int qi = traits::qi;
  constexpr int vdr = traits::vdr;
  constexpr int nwarps = matvec_warps(ncols_dst);
  constexpr int rows_per_cuda_block = matvec_rows_per_block(type, ncols_dst, small_k);
  constexpr int warp_size = kWarpSize;

  const int tid = warp_size * threadIdx.y + threadIdx.x;
  const int row0 = rows_per_cuda_block * blockIdx.x;
  const int blocks_per_row_x = ncols_x / qk;
  constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;

  const std::uint32_t channel_dst = blockIdx.y;
  std::uint32_t channel_x;
  std::uint32_t channel_y;
  if (ncols_dst == 1 && ids) {
    const std::int32_t id = ids[channel_dst];
    if (id < 0) {
      // a negative id skips the expert, its rows of the result are zero
      if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block &&
          std::uint32_t(row0 + threadIdx.x) < nrows_x) {
        dst[channel_dst * stride_channel_dst + row0 + threadIdx.x] = 0.0f;
      }
      return;
    }
    channel_x = id;
    channel_y = channel_dst % nchannels_y;
  } else {
    channel_x = 0;
    channel_y = channel_dst;
  }

  // partial sum for each thread
  float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};

  const block_q8_1* y = ((const block_q8_1*)vy) + channel_y * stride_channel_y;
  const int kbx_offset = channel_x * stride_channel_x + row0 * stride_row_x;

  for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
    const int kby = kbx * (qk / QK8_1); // y block index that aligns with kbx

    // x block quant index when casting the quants to int
    const int kqs = vdr * (tid % (qi / vdr));

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
      for (int i = 0; i < rows_per_cuda_block; ++i) {
        if (rows_per_cuda_block == 1 || std::uint32_t(row0 + i) < nrows_x) {
          tmp[j][i] += traits::vec_dot(vx, &y[j * stride_col_y + kby],
                                       kbx_offset + i * stride_row_x + kbx, kqs);
        }
      }
    }
  }

  __shared__ float tmp_shared[nwarps - 1 > 0 ? nwarps - 1 : 1][ncols_dst][rows_per_cuda_block]
                             [warp_size];

  if (threadIdx.y > 0) {
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
      for (int i = 0; i < rows_per_cuda_block; ++i) {
        tmp_shared[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
      }
    }
  }
  __syncthreads();
  if (threadIdx.y > 0) {
    return;
  }

  dst += channel_dst * stride_channel_dst + row0;

  // sum up partial sums and write back result
#pragma unroll
  for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
    for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
      for (int l = 0; l < nwarps - 1; ++l) {
        tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
      }

      tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);

      if (threadIdx.x == i && (rows_per_cuda_block == 1 || std::uint32_t(row0 + i) < nrows_x)) {
        dst[j * stride_col_dst + i] = tmp[j][i];
      }
    }
  }
}

// Expert tokens llama.cpp gives to MMVQ on compute capability 8.6
// (get_mmvq_mmid_max_batch_turing_plus), the bound of mul_mat_vec_q_moe's blocks.
constexpr int moe_max_tokens(GgmlType type) {
  switch (type) {
  case GgmlType::kIQ2_S:
  case GgmlType::kIQ3_XXS:
    return 7;
  case GgmlType::kIQ3_S:
    return 6;
  default:
    return 8;
  }
}

// Expert product of several tokens: one warp per token (threadIdx.y), blockIdx.y the expert slot.
template <GgmlType type, int c_rows_per_block>
__launch_bounds__(moe_max_tokens(type) * kWarpSize, 1) __global__
    void mul_mat_vec_q_moe(const void* __restrict__ vx, const void* __restrict__ vy,
                           const std::int32_t* __restrict__ ids, float* __restrict__ dst,
                           const std::uint32_t ncols_x, const std::uint32_t nchannels_y,
                           const std::uint32_t nrows_x, const std::uint32_t stride_row_x,
                           const std::uint32_t stride_col_y, const std::uint32_t stride_col_dst,
                           const std::uint32_t stride_channel_x,
                           const std::uint32_t stride_channel_y,
                           const std::uint32_t stride_channel_dst, const std::uint32_t ncols_dst,
                           const std::uint32_t ids_stride) {
  using traits = type_traits<type>;
  constexpr int qk = traits::qk;
  constexpr int qi = traits::qi;
  constexpr int vdr = traits::vdr;
  constexpr int warp_size = kWarpSize;

  const std::uint32_t token_idx = threadIdx.y;
  const int row0 = c_rows_per_block * blockIdx.x;
  const int blocks_per_row_x = ncols_x / qk;
  constexpr int blocks_per_iter = vdr * warp_size / qi;

  const std::uint32_t channel_dst = blockIdx.y;

  if (token_idx >= ncols_dst) {
    return;
  }

  const std::int32_t id = ids[channel_dst + token_idx * ids_stride];
  if (id < 0) {
    // a negative id skips the expert, its rows of the result are zero
    if (threadIdx.x < c_rows_per_block &&
        (c_rows_per_block == 1 || std::uint32_t(row0 + threadIdx.x) < nrows_x)) {
      dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row0 + threadIdx.x] =
          0.0f;
    }
    return;
  }
  const std::uint32_t channel_x = id;
  const std::uint32_t channel_y = channel_dst % nchannels_y;

  const block_q8_1* y =
      ((const block_q8_1*)vy) + channel_y * stride_channel_y + token_idx * stride_col_y;
  const int kbx_offset = channel_x * stride_channel_x + row0 * stride_row_x;

  // partial sum for each thread
  float tmp[c_rows_per_block] = {0.0f};

  for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
    const int kby = kbx * (qk / QK8_1);
    const int kqs = vdr * (threadIdx.x % (qi / vdr));

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
      if (c_rows_per_block == 1 || std::uint32_t(row0 + i) < nrows_x) {
        tmp[i] += traits::vec_dot(vx, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
      }
    }
  }

  // Warp-level reduction only - no shared memory needed
#pragma unroll
  for (int i = 0; i < c_rows_per_block; ++i) {
    tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
  }

  // Write results
  if (threadIdx.x < c_rows_per_block &&
      (c_rows_per_block == 1 || std::uint32_t(row0 + threadIdx.x) < nrows_x)) {
    dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row0 + threadIdx.x] =
        tmp[threadIdx.x];
  }
}

// The shape of one product, in the units the kernels take.
struct MatvecShape {
  std::uint32_t ncols_x = 0;          // weight columns
  std::uint32_t nrows_x = 0;          // weight rows per matrix
  std::uint32_t ncols_dst = 0;        // activation columns (tokens)
  std::uint32_t nchannels_y = 1;      // activation rows per token
  std::uint32_t nchannels_dst = 1;    // output channels (expert slots)
  std::uint32_t stride_row_x = 0;     // blocks per weight row
  std::uint32_t stride_channel_x = 0; // blocks per weight matrix
  std::uint32_t stride_col_y = 0;
  std::uint32_t stride_channel_y = 0;
  std::uint32_t stride_col_dst = 0;
  std::uint32_t stride_channel_dst = 0;
  std::uint32_t ids_stride = 0;
};

template <GgmlType type, int ncols_dst, bool small_k>
Status launch_matvec(const void* vx, const void* vy, const std::int32_t* ids, float* dst,
                     const MatvecShape& s, cudaStream_t stream) {
  constexpr int rows_per_block = matvec_rows_per_block(type, ncols_dst, small_k);
  const std::int64_t nblocks =
      (static_cast<std::int64_t>(s.nrows_x) + rows_per_block - 1) / rows_per_block;
  COOKILLM_RETURN_IF_ERROR(check_grid_x(nblocks));
  const dim3 grid(static_cast<unsigned>(nblocks), s.nchannels_dst, 1);
  const dim3 block(kWarpSize, matvec_warps(ncols_dst), 1);
  mul_mat_vec_q<type, ncols_dst, small_k><<<grid, block, 0, stream>>>(
      vx, vy, ids, dst, s.ncols_x, s.nrows_x, s.nchannels_y, s.stride_row_x, s.stride_col_y,
      s.stride_col_dst, s.stride_channel_x, s.stride_channel_y, s.stride_channel_dst);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

// should_use_small_k in mmvq.cu: with few blocks per row, one warp per row instead of one row per
// CUDA block. On Turing and later IQ3_XXS and IQ3_S keep one row per CUDA block.
template <GgmlType type> bool use_small_k(std::uint32_t ncols_x) {
  using traits = type_traits<type>;
  const int blocks_per_row_x = static_cast<int>(ncols_x) / traits::qk;
  const int blocks_per_iter_1warp = traits::vdr * kWarpSize / traits::qi;
  const int nwarps = matvec_warps(1);
  if (type == GgmlType::kIQ3_XXS || type == GgmlType::kIQ3_S) {
    return false;
  }
  return nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;
}

template <GgmlType type>
Status launch_for_type(const void* vx, const void* vy, const std::int32_t* ids, float* dst,
                       const MatvecShape& s, cudaStream_t stream) {
  if (ids != nullptr && s.ncols_dst > 1) {
    constexpr int rows_per_block = 2;
    const std::int64_t nblocks =
        (static_cast<std::int64_t>(s.nrows_x) + rows_per_block - 1) / rows_per_block;
    COOKILLM_RETURN_IF_ERROR(check_grid_x(nblocks));
    const dim3 grid(static_cast<unsigned>(nblocks), s.nchannels_dst, 1);
    const dim3 block(kWarpSize, s.ncols_dst, 1);
    mul_mat_vec_q_moe<type, rows_per_block><<<grid, block, 0, stream>>>(
        vx, vy, ids, dst, s.ncols_x, s.nchannels_y, s.nrows_x, s.stride_row_x, s.stride_col_y,
        s.stride_col_dst, s.stride_channel_x, s.stride_channel_y, s.stride_channel_dst, s.ncols_dst,
        s.ids_stride);
    COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::ok();
  }
  switch (s.ncols_dst) {
  case 1:
    return use_small_k<type>(s.ncols_x)
               ? launch_matvec<type, 1, true>(vx, vy, ids, dst, s, stream)
               : launch_matvec<type, 1, false>(vx, vy, ids, dst, s, stream);
  case 2:
    return launch_matvec<type, 2, false>(vx, vy, ids, dst, s, stream);
  case 3:
    return launch_matvec<type, 3, false>(vx, vy, ids, dst, s, stream);
  case 4:
    return launch_matvec<type, 4, false>(vx, vy, ids, dst, s, stream);
  case 5:
    return launch_matvec<type, 5, false>(vx, vy, ids, dst, s, stream);
  case 6:
    return launch_matvec<type, 6, false>(vx, vy, ids, dst, s, stream);
  case 7:
    return launch_matvec<type, 7, false>(vx, vy, ids, dst, s, stream);
  case 8:
    return launch_matvec<type, 8, false>(vx, vy, ids, dst, s, stream);
  default:
    return Status(StatusCode::kInvalidArgument, "ggml_matvec: more than 8 columns");
  }
}

Status launch(GgmlType type, const void* vx, const void* vy, const std::int32_t* ids, float* dst,
              const MatvecShape& s, cudaStream_t stream) {
  switch (type) {
  case GgmlType::kQ8_0:
    return launch_for_type<GgmlType::kQ8_0>(vx, vy, ids, dst, s, stream);
  case GgmlType::kQ4_K:
    return launch_for_type<GgmlType::kQ4_K>(vx, vy, ids, dst, s, stream);
  case GgmlType::kQ5_K:
    return launch_for_type<GgmlType::kQ5_K>(vx, vy, ids, dst, s, stream);
  case GgmlType::kQ6_K:
    return launch_for_type<GgmlType::kQ6_K>(vx, vy, ids, dst, s, stream);
  case GgmlType::kIQ1_M:
    return launch_for_type<GgmlType::kIQ1_M>(vx, vy, ids, dst, s, stream);
  case GgmlType::kIQ2_XXS:
    return launch_for_type<GgmlType::kIQ2_XXS>(vx, vy, ids, dst, s, stream);
  case GgmlType::kIQ2_XS:
    return launch_for_type<GgmlType::kIQ2_XS>(vx, vy, ids, dst, s, stream);
  case GgmlType::kIQ2_S:
    return launch_for_type<GgmlType::kIQ2_S>(vx, vy, ids, dst, s, stream);
  case GgmlType::kIQ3_XXS:
    return launch_for_type<GgmlType::kIQ3_XXS>(vx, vy, ids, dst, s, stream);
  case GgmlType::kIQ3_S:
    return launch_for_type<GgmlType::kIQ3_S>(vx, vy, ids, dst, s, stream);
  case GgmlType::kIQ4_XS:
    return launch_for_type<GgmlType::kIQ4_XS>(vx, vy, ids, dst, s, stream);
  default:
    return Status(StatusCode::kInvalidArgument, "ggml_matvec: unsupported type");
  }
}

std::uint32_t q8_1_blocks(std::int64_t cols) {
  return static_cast<std::uint32_t>(cols / QK8_1);
}

} // namespace

Status quantize_q8_1(CudaBackend& backend, const TensorView& out, const TensorView& in) {
  const std::int64_t rows = in.shape()[0];
  const std::int64_t cols = in.shape()[1];
  if (rows == 0 || cols == 0) {
    return Status::ok();
  }
  const std::int64_t blocks_x = (cols + kQuantizeBlockSize - 1) / kQuantizeBlockSize;
  COOKILLM_RETURN_IF_ERROR(check_grid_x(blocks_x));
  if (rows > 65535) {
    return Status(StatusCode::kInvalidArgument,
                  "quantize_q8_1: " + std::to_string(rows) + " rows, more than a grid holds");
  }
  const dim3 grid(static_cast<unsigned>(blocks_x), static_cast<unsigned>(rows), 1);
  quantize_q8_1<<<grid, kQuantizeBlockSize, 0, backend.stream()>>>(
      static_cast<const float*>(in.data()), static_cast<block_q8_1*>(out.data()), cols);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status ggml_matvec(CudaBackend& backend, const TensorView& out, const TensorView& weights,
                   GgmlType type, const TensorView& in) {
  const std::int64_t ncols = out.shape()[0];
  const std::int64_t nrows = out.shape()[1];
  if (ncols == 0 || nrows == 0) {
    return Status::ok();
  }
  const std::int64_t cols = in.shape()[1] / static_cast<std::int64_t>(sizeof(block_q8_1)) * QK8_1;
  MatvecShape s;
  s.ncols_x = static_cast<std::uint32_t>(cols);
  s.nrows_x = static_cast<std::uint32_t>(nrows);
  s.ncols_dst = static_cast<std::uint32_t>(ncols);
  s.stride_row_x = static_cast<std::uint32_t>(cols / ggml_block_size(type));
  s.stride_col_y = q8_1_blocks(cols);
  s.stride_col_dst = static_cast<std::uint32_t>(nrows);
  return launch(type, weights.data(), in.data(), nullptr, static_cast<float*>(out.data()), s,
                backend.stream());
}

Status ggml_matvec_experts(CudaBackend& backend, const TensorView& out, const TensorView& weights,
                           GgmlType type, const TensorView& in, const TensorView& ids) {
  const std::int64_t tokens = out.shape()[0];
  const std::int64_t slots = out.shape()[1];
  const std::int64_t nrows = out.shape()[2];
  if (tokens == 0 || slots == 0 || nrows == 0) {
    return Status::ok();
  }
  const std::int64_t n_in = in.shape()[1];
  const std::int64_t cols = in.shape()[2] / static_cast<std::int64_t>(sizeof(block_q8_1)) * QK8_1;
  const std::int64_t blocks_per_row = cols / ggml_block_size(type);
  MatvecShape s;
  s.ncols_x = static_cast<std::uint32_t>(cols);
  s.nrows_x = static_cast<std::uint32_t>(nrows);
  s.ncols_dst = static_cast<std::uint32_t>(tokens);
  s.nchannels_y = static_cast<std::uint32_t>(n_in);
  s.nchannels_dst = static_cast<std::uint32_t>(slots);
  s.stride_row_x = static_cast<std::uint32_t>(blocks_per_row);
  s.stride_channel_x = static_cast<std::uint32_t>(blocks_per_row * nrows);
  s.stride_channel_y = q8_1_blocks(cols);
  s.stride_col_y = static_cast<std::uint32_t>(n_in) * q8_1_blocks(cols);
  s.stride_channel_dst = static_cast<std::uint32_t>(nrows);
  s.stride_col_dst = static_cast<std::uint32_t>(nrows * slots);
  s.ids_stride = static_cast<std::uint32_t>(slots);
  return launch(type, weights.data(), in.data(), static_cast<const std::int32_t*>(ids.data()),
                static_cast<float*>(out.data()), s, backend.stream());
}

} // namespace cookillm::cuda
