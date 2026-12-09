// CUDA matrix-vector products over ggml block formats, and the q8_1 quantization of their
// activations. The kernels are ported from ggml/src/ggml-cuda/mmvq.cu and quantize.cu of llama.cpp
// (commit 7c02357), copyright the ggml authors, MIT License (see third_party/ggml/LICENSE), and the
// launch shapes are the ones mmvq.cu picks on compute capability 8.6 (its generic parameter table).
// This file is compiled with -use_fast_math, as llama.cpp's CUDA code is, so that every division,
// fused multiply-add and flush of subnormals happens as in llama.cpp's build and the results match
// its kernels bit for bit.
//
// Kept from llama.cpp's fusion: the gate of a SwiGLU feed-forward, up * silu(gate) in one kernel.
// Left out from llama.cpp: the other fused activations, biases and scales, the shared expert in
// the routed experts' launch, the sample dimension, programmatic dependent launch, and the
// parameter tables of other GPUs. Added: for one activation column and
// short rows, mul_mat_vec_q_packed computes several rows per CUDA block with the same arithmetic.
// Changed: rows past the end of the matrix are neither read nor written. llama.cpp's kernels read
// whole blocks of rows and, for an expert product of one token, bound the writes by the size of the
// whole output, which is safe only when the row count is a multiple of the rows per CUDA block, as
// it is in real models.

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

// ggml_cuda_op_silu_single in llama.cpp's unary.cuh, for the gate of a fused SwiGLU.
__device__ __forceinline__ float silu(float x) {
  return x / (1.0f + expf(-x));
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
// Strides count blocks for x, q8_1 blocks for y and floats for dst. With glu, vx holds the up
// weights, vgate the gate weights of the same shape, and the result is up * silu(gate), as in
// llama.cpp's has_fusion path.
template <GgmlType type, int ncols_dst, bool small_k, bool glu>
__launch_bounds__(matvec_warps(ncols_dst) * kWarpSize, 1) __global__
    void mul_mat_vec_q(const void* __restrict__ vx, const void* __restrict__ vgate,
                       const void* __restrict__ vy, const std::int32_t* __restrict__ ids,
                       float* __restrict__ dst, const std::uint32_t ncols_x,
                       const std::uint32_t nrows_x, const std::uint32_t nchannels_y,
                       const std::uint32_t stride_row_x, const std::uint32_t stride_col_y,
                       const std::uint32_t stride_col_dst, const std::uint32_t stride_channel_x,
                       const std::uint32_t stride_channel_y,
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
  [[maybe_unused]] float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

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
          if constexpr (glu) {
            tmp_gate[j][i] += traits::vec_dot(vgate, &y[j * stride_col_y + kby],
                                              kbx_offset + i * stride_row_x + kbx, kqs);
          }
        }
      }
    }
  }

  __shared__ float tmp_shared[nwarps - 1 > 0 ? nwarps - 1 : 1][ncols_dst][rows_per_cuda_block]
                             [warp_size];
  [[maybe_unused]] __shared__ float tmp_shared_gate[glu && nwarps - 1 > 0 ? nwarps - 1 : 1]
                                                   [ncols_dst][rows_per_cuda_block][warp_size];

  if (threadIdx.y > 0) {
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
      for (int i = 0; i < rows_per_cuda_block; ++i) {
        tmp_shared[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
        if constexpr (glu) {
          tmp_shared_gate[threadIdx.y - 1][j][i][threadIdx.x] = tmp_gate[j][i];
        }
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
        if constexpr (glu) {
          tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
        }
      }

      tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
      if constexpr (glu) {
        tmp_gate[j][i] = warp_reduce_sum<warp_size>(tmp_gate[j][i]);
      }

      if (threadIdx.x == i && (rows_per_cuda_block == 1 || std::uint32_t(row0 + i) < nrows_x)) {
        float result = tmp[j][i];
        if constexpr (glu) {
          result *= silu(tmp_gate[j][i]);
        }
        dst[j * stride_col_dst + i] = result;
      }
    }
  }
}

// One activation column against rows short enough that llama.cpp's mul_mat_vec_q leaves most of
// its threads idle: with blocks_per_row * qi / vdr <= 64 every thread of the CUDA block does at
// most one dot product, and the threads past that count add zeros. This kernel gives each row only
// row_threads threads (that count rounded up to a power of two), so one CUDA block of four warps
// computes 128 / row_threads rows. A row's threads hold the same values as llama.cpp's threads
// 0 to row_threads - 1, and the sums meet in the same order: llama.cpp adds the other warps'
// partial sums (zeros past the first row_threads threads) to the first warp's and then reduces
// across the warp, halving the shuffle distance from 16; the shuffles that cross the
// row_threads boundary only add zeros. So the results equal llama.cpp's bit for bit.
// With glu, as in mul_mat_vec_q.
template <GgmlType type, int row_threads, bool glu>
__launch_bounds__(4 * kWarpSize, 1) __global__
    void mul_mat_vec_q_packed(const void* __restrict__ vx, const void* __restrict__ vgate,
                              const void* __restrict__ vy, const std::int32_t* __restrict__ ids,
                              float* __restrict__ dst, const std::uint32_t ncols_x,
                              const std::uint32_t nrows_x, const std::uint32_t nchannels_y,
                              const std::uint32_t stride_row_x,
                              const std::uint32_t stride_channel_x,
                              const std::uint32_t stride_channel_y,
                              const std::uint32_t stride_channel_dst) {
  static_assert(row_threads == 64 || (row_threads >= 2 && row_threads <= kWarpSize &&
                                      (row_threads & (row_threads - 1)) == 0),
                "row_threads is a power of two up to a warp, or two warps");
  using traits = type_traits<type>;
  constexpr int qk = traits::qk;
  constexpr int qi = traits::qi;
  constexpr int vdr = traits::vdr;
  constexpr int nwarps = 4;
  constexpr int lanes = row_threads < kWarpSize ? row_threads : kWarpSize;
  constexpr int rows_per_cuda_block = nwarps * kWarpSize / row_threads;

  const int tid = kWarpSize * threadIdx.y + threadIdx.x;
  const int row_in_block = tid / row_threads;
  const int t = tid % row_threads; // the thread of llama.cpp's CUDA block this one stands for
  const std::uint32_t row = rows_per_cuda_block * blockIdx.x + row_in_block;
  const int blocks_per_row_x = ncols_x / qk;

  const std::uint32_t channel_dst = blockIdx.y;
  std::uint32_t channel_x = 0;
  std::uint32_t channel_y = channel_dst;
  if (ids) {
    const std::int32_t id = ids[channel_dst];
    if (id < 0) {
      // a negative id skips the expert, its rows of the result are zero
      if (t == 0 && row < nrows_x) {
        dst[channel_dst * stride_channel_dst + row] = 0.0f;
      }
      return;
    }
    channel_x = id;
    channel_y = channel_dst % nchannels_y;
  }

  const block_q8_1* y = ((const block_q8_1*)vy) + channel_y * stride_channel_y;
  const int kbx = t / (qi / vdr);
  const int kqs = vdr * (t % (qi / vdr));

  float tmp = 0.0f;
  [[maybe_unused]] float tmp_gate = 0.0f;
  if (row < nrows_x && kbx < blocks_per_row_x) {
    const int kbx_x = channel_x * stride_channel_x + row * stride_row_x + kbx;
    tmp += traits::vec_dot(vx, &y[kbx * (qk / QK8_1)], kbx_x, kqs);
    if constexpr (glu) {
      tmp_gate += traits::vec_dot(vgate, &y[kbx * (qk / QK8_1)], kbx_x, kqs);
    }
  }

  if constexpr (row_threads > kWarpSize) {
    // two warps per row: the second hands its partial sums to the first
    __shared__ float second_warp[rows_per_cuda_block][kWarpSize];
    [[maybe_unused]] __shared__ float second_warp_gate[glu ? rows_per_cuda_block : 1][kWarpSize];
    const bool second = t >= kWarpSize;
    if (second) {
      second_warp[row_in_block][threadIdx.x] = tmp;
      if constexpr (glu) {
        second_warp_gate[row_in_block][threadIdx.x] = tmp_gate;
      }
    }
    __syncthreads();
    if (second) {
      return;
    }
    tmp += second_warp[row_in_block][threadIdx.x];
    if constexpr (glu) {
      tmp_gate += second_warp_gate[row_in_block][threadIdx.x];
    }
  }

  tmp = warp_reduce_sum<lanes>(tmp);
  if constexpr (glu) {
    tmp_gate = warp_reduce_sum<lanes>(tmp_gate);
  }

  if (t == 0 && row < nrows_x) {
    float result = tmp;
    if constexpr (glu) {
      result *= silu(tmp_gate);
    }
    dst[channel_dst * stride_channel_dst + row] = result;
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
// With glu, as in mul_mat_vec_q.
template <GgmlType type, int c_rows_per_block, bool glu>
__launch_bounds__(moe_max_tokens(type) * kWarpSize, 1) __global__
    void mul_mat_vec_q_moe(const void* __restrict__ vx, const void* __restrict__ vgate,
                           const void* __restrict__ vy, const std::int32_t* __restrict__ ids,
                           float* __restrict__ dst, const std::uint32_t ncols_x,
                           const std::uint32_t nchannels_y, const std::uint32_t nrows_x,
                           const std::uint32_t stride_row_x, const std::uint32_t stride_col_y,
                           const std::uint32_t stride_col_dst, const std::uint32_t stride_channel_x,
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
  [[maybe_unused]] float tmp_gate[c_rows_per_block] = {0.0f};

  for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
    const int kby = kbx * (qk / QK8_1);
    const int kqs = vdr * (threadIdx.x % (qi / vdr));

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
      if (c_rows_per_block == 1 || std::uint32_t(row0 + i) < nrows_x) {
        tmp[i] += traits::vec_dot(vx, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
        if constexpr (glu) {
          tmp_gate[i] += traits::vec_dot(vgate, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
        }
      }
    }
  }

  // Warp-level reduction only - no shared memory needed
#pragma unroll
  for (int i = 0; i < c_rows_per_block; ++i) {
    tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
    if constexpr (glu) {
      tmp_gate[i] = warp_reduce_sum<warp_size>(tmp_gate[i]);
    }
  }

  // Write results
  if (threadIdx.x < c_rows_per_block &&
      (c_rows_per_block == 1 || std::uint32_t(row0 + threadIdx.x) < nrows_x)) {
    float result = tmp[threadIdx.x];
    if constexpr (glu) {
      result *= silu(tmp_gate[threadIdx.x]);
    }
    dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row0 + threadIdx.x] =
        result;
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

// Launches take `vgate` null for a plain product, or the gate weights for up * silu(gate) with
// vx the up weights.
template <GgmlType type, int ncols_dst, bool small_k>
Status launch_matvec(const void* vx, const void* vgate, const void* vy, const std::int32_t* ids,
                     float* dst, const MatvecShape& s, cudaStream_t stream) {
  constexpr int rows_per_block = matvec_rows_per_block(type, ncols_dst, small_k);
  const std::int64_t nblocks =
      (static_cast<std::int64_t>(s.nrows_x) + rows_per_block - 1) / rows_per_block;
  COOKILLM_RETURN_IF_ERROR(check_grid_x(nblocks));
  const dim3 grid(static_cast<unsigned>(nblocks), s.nchannels_dst, 1);
  const dim3 block(kWarpSize, matvec_warps(ncols_dst), 1);
  if (vgate != nullptr) {
    mul_mat_vec_q<type, ncols_dst, small_k, true>
        <<<grid, block, 0, stream>>>(vx, vgate, vy, ids, dst, s.ncols_x, s.nrows_x, s.nchannels_y,
                                     s.stride_row_x, s.stride_col_y, s.stride_col_dst,
                                     s.stride_channel_x, s.stride_channel_y, s.stride_channel_dst);
  } else {
    mul_mat_vec_q<type, ncols_dst, small_k, false>
        <<<grid, block, 0, stream>>>(vx, nullptr, vy, ids, dst, s.ncols_x, s.nrows_x, s.nchannels_y,
                                     s.stride_row_x, s.stride_col_y, s.stride_col_dst,
                                     s.stride_channel_x, s.stride_channel_y, s.stride_channel_dst);
  }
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

template <GgmlType type, int row_threads>
Status launch_packed(const void* vx, const void* vgate, const void* vy, const std::int32_t* ids,
                     float* dst, const MatvecShape& s, cudaStream_t stream) {
  constexpr int rows_per_block = 4 * kWarpSize / row_threads;
  const std::int64_t nblocks =
      (static_cast<std::int64_t>(s.nrows_x) + rows_per_block - 1) / rows_per_block;
  COOKILLM_RETURN_IF_ERROR(check_grid_x(nblocks));
  const dim3 grid(static_cast<unsigned>(nblocks), s.nchannels_dst, 1);
  const dim3 block(kWarpSize, 4, 1);
  if (vgate != nullptr) {
    mul_mat_vec_q_packed<type, row_threads, true><<<grid, block, 0, stream>>>(
        vx, vgate, vy, ids, dst, s.ncols_x, s.nrows_x, s.nchannels_y, s.stride_row_x,
        s.stride_channel_x, s.stride_channel_y, s.stride_channel_dst);
  } else {
    mul_mat_vec_q_packed<type, row_threads, false><<<grid, block, 0, stream>>>(
        vx, nullptr, vy, ids, dst, s.ncols_x, s.nrows_x, s.nchannels_y, s.stride_row_x,
        s.stride_channel_x, s.stride_channel_y, s.stride_channel_dst);
  }
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

// The threads mul_mat_vec_q_packed gives each row for one activation column: the threads that
// hold a block of the row, rounded up to a power of two. 0 where a row needs more than 64 threads,
// and mul_mat_vec_q runs as llama.cpp does.
template <GgmlType type> int packed_row_threads(std::uint32_t ncols_x) {
  using traits = type_traits<type>;
  const int busy = static_cast<int>(ncols_x) / traits::qk * (traits::qi / traits::vdr);
  if (busy > 64) {
    return 0;
  }
  int row_threads = 2;
  while (row_threads < busy) {
    row_threads *= 2;
  }
  return row_threads;
}

template <GgmlType type>
Status launch_one_column(const void* vx, const void* vgate, const void* vy, const std::int32_t* ids,
                         float* dst, const MatvecShape& s, cudaStream_t stream) {
  switch (packed_row_threads<type>(s.ncols_x)) {
  case 2:
    return launch_packed<type, 2>(vx, vgate, vy, ids, dst, s, stream);
  case 4:
    return launch_packed<type, 4>(vx, vgate, vy, ids, dst, s, stream);
  case 8:
    return launch_packed<type, 8>(vx, vgate, vy, ids, dst, s, stream);
  case 16:
    return launch_packed<type, 16>(vx, vgate, vy, ids, dst, s, stream);
  case 32:
    return launch_packed<type, 32>(vx, vgate, vy, ids, dst, s, stream);
  case 64:
    return launch_packed<type, 64>(vx, vgate, vy, ids, dst, s, stream);
  default:
    return use_small_k<type>(s.ncols_x)
               ? launch_matvec<type, 1, true>(vx, vgate, vy, ids, dst, s, stream)
               : launch_matvec<type, 1, false>(vx, vgate, vy, ids, dst, s, stream);
  }
}

template <GgmlType type>
Status launch_for_type(const void* vx, const void* vgate, const void* vy, const std::int32_t* ids,
                       float* dst, const MatvecShape& s, cudaStream_t stream) {
  if (ids != nullptr && s.ncols_dst > 1) {
    constexpr int rows_per_block = 2;
    const std::int64_t nblocks =
        (static_cast<std::int64_t>(s.nrows_x) + rows_per_block - 1) / rows_per_block;
    COOKILLM_RETURN_IF_ERROR(check_grid_x(nblocks));
    const dim3 grid(static_cast<unsigned>(nblocks), s.nchannels_dst, 1);
    const dim3 block(kWarpSize, s.ncols_dst, 1);
    if (vgate != nullptr) {
      mul_mat_vec_q_moe<type, rows_per_block, true><<<grid, block, 0, stream>>>(
          vx, vgate, vy, ids, dst, s.ncols_x, s.nchannels_y, s.nrows_x, s.stride_row_x,
          s.stride_col_y, s.stride_col_dst, s.stride_channel_x, s.stride_channel_y,
          s.stride_channel_dst, s.ncols_dst, s.ids_stride);
    } else {
      mul_mat_vec_q_moe<type, rows_per_block, false><<<grid, block, 0, stream>>>(
          vx, nullptr, vy, ids, dst, s.ncols_x, s.nchannels_y, s.nrows_x, s.stride_row_x,
          s.stride_col_y, s.stride_col_dst, s.stride_channel_x, s.stride_channel_y,
          s.stride_channel_dst, s.ncols_dst, s.ids_stride);
    }
    COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    return Status::ok();
  }
  switch (s.ncols_dst) {
  case 1:
    return launch_one_column<type>(vx, vgate, vy, ids, dst, s, stream);
  case 2:
    return launch_matvec<type, 2, false>(vx, vgate, vy, ids, dst, s, stream);
  case 3:
    return launch_matvec<type, 3, false>(vx, vgate, vy, ids, dst, s, stream);
  case 4:
    return launch_matvec<type, 4, false>(vx, vgate, vy, ids, dst, s, stream);
  case 5:
    return launch_matvec<type, 5, false>(vx, vgate, vy, ids, dst, s, stream);
  case 6:
    return launch_matvec<type, 6, false>(vx, vgate, vy, ids, dst, s, stream);
  case 7:
    return launch_matvec<type, 7, false>(vx, vgate, vy, ids, dst, s, stream);
  case 8:
    return launch_matvec<type, 8, false>(vx, vgate, vy, ids, dst, s, stream);
  default:
    return Status(StatusCode::kInvalidArgument, "ggml_matvec: more than 8 columns");
  }
}

Status launch(GgmlType type, const void* vx, const void* vgate, const void* vy,
              const std::int32_t* ids, float* dst, const MatvecShape& s, cudaStream_t stream) {
  switch (type) {
  case GgmlType::kQ8_0:
    return launch_for_type<GgmlType::kQ8_0>(vx, vgate, vy, ids, dst, s, stream);
  case GgmlType::kQ4_K:
    return launch_for_type<GgmlType::kQ4_K>(vx, vgate, vy, ids, dst, s, stream);
  case GgmlType::kQ5_K:
    return launch_for_type<GgmlType::kQ5_K>(vx, vgate, vy, ids, dst, s, stream);
  case GgmlType::kQ6_K:
    return launch_for_type<GgmlType::kQ6_K>(vx, vgate, vy, ids, dst, s, stream);
  case GgmlType::kIQ1_M:
    return launch_for_type<GgmlType::kIQ1_M>(vx, vgate, vy, ids, dst, s, stream);
  case GgmlType::kIQ2_XXS:
    return launch_for_type<GgmlType::kIQ2_XXS>(vx, vgate, vy, ids, dst, s, stream);
  case GgmlType::kIQ2_XS:
    return launch_for_type<GgmlType::kIQ2_XS>(vx, vgate, vy, ids, dst, s, stream);
  case GgmlType::kIQ2_S:
    return launch_for_type<GgmlType::kIQ2_S>(vx, vgate, vy, ids, dst, s, stream);
  case GgmlType::kIQ3_XXS:
    return launch_for_type<GgmlType::kIQ3_XXS>(vx, vgate, vy, ids, dst, s, stream);
  case GgmlType::kIQ3_S:
    return launch_for_type<GgmlType::kIQ3_S>(vx, vgate, vy, ids, dst, s, stream);
  case GgmlType::kIQ4_XS:
    return launch_for_type<GgmlType::kIQ4_XS>(vx, vgate, vy, ids, dst, s, stream);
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

namespace {

// The shape of out = in times weights transposed: out F32 [n, rows], in q8_1 [n, cols / 32 * 36].
MatvecShape plain_shape(GgmlType type, const TensorView& out, const TensorView& in) {
  const std::int64_t ncols = out.shape()[0];
  const std::int64_t nrows = out.shape()[1];
  const std::int64_t cols = in.shape()[1] / static_cast<std::int64_t>(sizeof(block_q8_1)) * QK8_1;
  MatvecShape s;
  s.ncols_x = static_cast<std::uint32_t>(cols);
  s.nrows_x = static_cast<std::uint32_t>(nrows);
  s.ncols_dst = static_cast<std::uint32_t>(ncols);
  s.stride_row_x = static_cast<std::uint32_t>(cols / ggml_block_size(type));
  s.stride_col_y = q8_1_blocks(cols);
  s.stride_col_dst = static_cast<std::uint32_t>(nrows);
  return s;
}

// The shape of an expert product: out F32 [tokens, slots, rows], in q8_1 [tokens, n_in, ...].
MatvecShape experts_shape(GgmlType type, const TensorView& out, const TensorView& in) {
  const std::int64_t tokens = out.shape()[0];
  const std::int64_t slots = out.shape()[1];
  const std::int64_t nrows = out.shape()[2];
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
  return s;
}

bool empty(const TensorView& out) {
  return out.shape().product() == 0;
}

} // namespace

Status ggml_matvec(CudaBackend& backend, const TensorView& out, const TensorView& weights,
                   GgmlType type, const TensorView& in) {
  if (empty(out)) {
    return Status::ok();
  }
  return launch(type, weights.data(), nullptr, in.data(), nullptr, static_cast<float*>(out.data()),
                plain_shape(type, out, in), backend.stream());
}

Status ggml_matvec_glu(CudaBackend& backend, const TensorView& out, const TensorView& gate,
                       const TensorView& up, GgmlType type, const TensorView& in) {
  if (empty(out)) {
    return Status::ok();
  }
  return launch(type, up.data(), gate.data(), in.data(), nullptr, static_cast<float*>(out.data()),
                plain_shape(type, out, in), backend.stream());
}

Status ggml_matvec_experts(CudaBackend& backend, const TensorView& out, const TensorView& weights,
                           GgmlType type, const TensorView& in, const TensorView& ids) {
  if (empty(out)) {
    return Status::ok();
  }
  return launch(type, weights.data(), nullptr, in.data(),
                static_cast<const std::int32_t*>(ids.data()), static_cast<float*>(out.data()),
                experts_shape(type, out, in), backend.stream());
}

Status ggml_matvec_experts_glu(CudaBackend& backend, const TensorView& out, const TensorView& gate,
                               const TensorView& up, GgmlType type, const TensorView& in,
                               const TensorView& ids) {
  if (empty(out)) {
    return Status::ok();
  }
  return launch(type, up.data(), gate.data(), in.data(),
                static_cast<const std::int32_t*>(ids.data()), static_cast<float*>(out.data()),
                experts_shape(type, out, in), backend.stream());
}

} // namespace cookillm::cuda
