// The IQ1_M expert products of kernels/cuda/iq1_m_experts.hpp. One CUDA block computes a tile of
// up to 64 tokens of one expert by 128 weight rows, walking the columns 64 at a time: its threads
// dequantize the tile's weights and convert its activations into shared memory, then each of its
// 8 warps multiplies a 32 by 32 part of the tile with mma.m16n8k16 (f16 inputs, float sums).

#include "core/cuda_check.hpp"
#include "kernels/cuda/iq1_m_experts.hpp"
#include "kernels/cuda/launch.hpp"
#include "kernels/cuda/mma_sm80.cuh"

#include <cstdint>

#include <cuda_fp16.h>

// After cookiLLM's headers: the ggml headers define macros of their own.
#include "common.cuh"
#include "mmid.cuh"

namespace cookillm::cuda {
namespace {

using sm80::ldmatrix_x4;
using sm80::mma_16816;

constexpr int kTokens = 64;         // tokens of a tile, the tile width of mm_ids_helper
constexpr int kRows = 128;          // weight rows of a tile
constexpr int kDepth = 64;          // columns per step of the walk
constexpr int kStride = kDepth + 8; // halves per row in shared memory, padded against conflicts
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kGroups = kDepth / 8;           // runs of 8 values per row and step
constexpr int kStepsPerBlock = QK_K / kDepth; // steps per IQ1_M block of 256 values
constexpr std::int64_t kWorkspaceAlign = 256;

std::int64_t aligned(std::int64_t bytes) {
  return (bytes + kWorkspaceAlign - 1) / kWorkspaceAlign * kWorkspaceAlign;
}

// The workspace: the id maps and the tile list of mm_ids_helper.
struct Workspace {
  std::int32_t* ids_in;  // per sorted entry, the row of the activations it reads
  std::int32_t* ids_out; // per sorted entry, the row of out it writes
  ggml_cuda_mm_id_tile_spec* tiles;
  int tile_count;
};

std::int64_t tile_count(std::int64_t entries, std::int64_t experts) {
  return (entries + kTokens - 1) / kTokens + experts;
}

Workspace split(const TensorView& workspace, std::int64_t entries, std::int64_t experts) {
  auto* base = static_cast<char*>(workspace.data());
  Workspace w;
  w.ids_in = reinterpret_cast<std::int32_t*>(base);
  base += aligned(entries * static_cast<std::int64_t>(sizeof(std::int32_t)));
  w.ids_out = reinterpret_cast<std::int32_t*>(base);
  base += aligned((entries + kTokens - 1) * static_cast<std::int64_t>(sizeof(std::int32_t)));
  w.tiles = reinterpret_cast<ggml_cuda_mm_id_tile_spec*>(base);
  w.tile_count = static_cast<int>(tile_count(entries, experts));
  return w;
}

// Values 8 * run to 8 * run + 7 of an IQ1_M block as f16, as dequantize_iq1_m of llama.cpp's
// dequantize.cuh computes the run its thread `run` writes (ib = run / 4, il = run % 4), rounded to
// half as its dequantize_block_iq1_m<half> stores them.
__device__ __forceinline__ uint4 iq1_m_run(const block_iq1_m& x, int run) {
  const int ib = run / 4;
  const int il = run % 4;
  const auto* sc = reinterpret_cast<const std::uint16_t*>(x.scales);
  iq1m_scale_t scale;
  scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
  const int ib16 = 2 * ib + il / 2;
  const float d =
      static_cast<float>(scale.f16) * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
  const std::uint8_t qh = x.qh[2 * ib + il / 2];
  const float delta = qh & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
  std::uint32_t grid32[2];
  grid32[0] = iq1s_grid_gpu[x.qs[4 * ib + il] | (((qh >> 4 * (il % 2)) & 7) << 8)];
  grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
  grid32[0] &= 0x0f0f0f0f;
  const auto* q = reinterpret_cast<const std::int8_t*>(grid32);
  uint4 packed;
  auto* h = reinterpret_cast<__half*>(&packed);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    h[j] = __float2half(d * (q[j] + delta));
  }
  return packed;
}

// A tile's operands in shared memory: each matrix's rows of the step, [kRows][kStride] halves,
// the activations of its tokens, [kTokens][kStride] halves, and the id maps of its tokens.
template <int kMatrices> struct Shared {
  __half weights[kMatrices][kRows * kStride];
  __half in[kTokens * kStride];
  std::int32_t ids_in[kTokens];
  std::int32_t ids_out[kTokens];
};

// One tile of tokens of one expert by kRows weight rows. Glu: two matrices (gate and up), and
// out = up * silu(gate).
template <bool kGlu>
__global__ void __launch_bounds__(kThreads)
    iq1_m_experts_kernel(float* __restrict__ out, const char* __restrict__ gate,
                         const char* __restrict__ up, const float* __restrict__ in,
                         const std::int32_t* __restrict__ ids_in,
                         const std::int32_t* __restrict__ ids_out,
                         const ggml_cuda_mm_id_tile_spec* __restrict__ tiles, int rows, int cols,
                         std::int64_t row_bytes) {
  constexpr int kMatrices = kGlu ? 2 : 1;
  __shared__ __align__(16) Shared<kMatrices> s;

  const ggml_cuda_mm_id_tile_spec tile = tiles[blockIdx.x];
  const int count = tile.col_high - tile.col_low;
  if (count <= 0 || tile.expert < 0) {
    return;
  }
  const int row0 = blockIdx.y * kRows;
  const int thread = threadIdx.x;
  const int lane = thread % 32;
  const int warp = thread / 32;
  const int warp_tokens = (warp % 2) * 32; // this warp's tokens and rows within the tile
  const int warp_rows = (warp / 2) * 32;

  if (thread < kTokens) {
    // Tokens past the tile's count read its last token's activations and write nothing.
    const int at = tile.col_low + min(thread, count - 1);
    s.ids_in[thread] = ids_in[at];
    s.ids_out[thread] = ids_out[at];
  }
  __syncthreads();

  const char* matrices[2] = {gate, up};
  const std::int64_t expert_offset = static_cast<std::int64_t>(tile.expert) * rows * row_bytes;

  float acc[kMatrices][2][4][4] = {};

  for (int step = 0; step < cols / kDepth; ++step) {
    const int block = step / kStepsPerBlock;
    const int first_run = (step % kStepsPerBlock) * kGroups;
    // Weights: kRows rows of kGroups runs, kThreads runs at a time.
#pragma unroll
    for (int i = 0; i < kRows * kGroups / kThreads; ++i) {
      const int index = thread + i * kThreads;
      const int r = index / kGroups;
      const int g = index % kGroups;
#pragma unroll
      for (int m = 0; m < kMatrices; ++m) {
        uint4 values = make_uint4(0, 0, 0, 0);
        if (row0 + r < rows) {
          const auto* blocks = reinterpret_cast<const block_iq1_m*>(
              matrices[m] + expert_offset + static_cast<std::int64_t>(row0 + r) * row_bytes);
          values = iq1_m_run(blocks[block], first_run + g);
        }
        *reinterpret_cast<uint4*>(&s.weights[m][r * kStride + g * 8]) = values;
      }
    }
    // Activations: kTokens rows of kDepth floats as f16, 4 at a time.
#pragma unroll
    for (int i = 0; i < kTokens * kDepth / 4 / kThreads; ++i) {
      const int index = thread + i * kThreads;
      const int t = index / (kDepth / 4);
      const int c = (index % (kDepth / 4)) * 4;
      const float4 v = *reinterpret_cast<const float4*>(
          in + static_cast<std::int64_t>(s.ids_in[t]) * cols + step * kDepth + c);
      const __half2 low = __floats2half2_rn(v.x, v.y);
      const __half2 high = __floats2half2_rn(v.z, v.w);
      uint2 packed;
      packed.x = *reinterpret_cast<const std::uint32_t*>(&low);
      packed.y = *reinterpret_cast<const std::uint32_t*>(&high);
      *reinterpret_cast<uint2*>(&s.in[t * kStride + c]) = packed;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < kDepth; k += 16) {
      std::uint32_t a[2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int t = warp_tokens + mt * 16 + lane % 16;
        ldmatrix_x4(a[mt], &s.in[t * kStride + k + (lane / 16) * 8]);
      }
#pragma unroll
      for (int m = 0; m < kMatrices; ++m) {
        std::uint32_t b[4][2];
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          const int r = warp_rows + pair * 16 + lane % 8 + (lane / 16) * 8;
          std::uint32_t frag[4];
          ldmatrix_x4(frag, &s.weights[m][r * kStride + k + ((lane / 8) % 2) * 8]);
          b[2 * pair][0] = frag[0];
          b[2 * pair][1] = frag[1];
          b[2 * pair + 1][0] = frag[2];
          b[2 * pair + 1][1] = frag[3];
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            mma_16816(acc[m][mt][nt], a[mt], b[nt][0], b[nt][1]);
          }
        }
      }
    }
    __syncthreads();
  }

  // acc[.][mt][nt]: values 0 and 1 are token lane / 4, rows 2 * (lane % 4) and the next; values 2
  // and 3 the token 8 further on.
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int upper = 0; upper < 2; ++upper) {
      const int t = warp_tokens + mt * 16 + lane / 4 + upper * 8;
      if (t >= count) {
        continue;
      }
      float* row_out = out + static_cast<std::int64_t>(s.ids_out[t]) * rows;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int r = row0 + warp_rows + nt * 8 + 2 * (lane % 4);
        if (r >= rows) {
          continue;
        }
        float2 v;
        if constexpr (kGlu) {
          const float g0 = acc[0][mt][nt][2 * upper];
          const float g1 = acc[0][mt][nt][2 * upper + 1];
          v.x = g0 / (1.0f + expf(-g0)) * acc[1][mt][nt][2 * upper];
          v.y = g1 / (1.0f + expf(-g1)) * acc[1][mt][nt][2 * upper + 1];
        } else {
          v.x = acc[0][mt][nt][2 * upper];
          v.y = acc[0][mt][nt][2 * upper + 1];
        }
        *reinterpret_cast<float2*>(&row_out[r]) = v;
      }
    }
  }
}

template <bool kGlu>
Status run(CudaBackend& backend, const TensorView& out, const TensorView& gate,
           const TensorView& up, const TensorView& in, const TensorView& ids,
           const TensorView& workspace) {
  const std::int64_t tokens = ids.shape()[0];
  const std::int64_t slots = ids.shape()[1];
  const std::int64_t experts = gate.shape()[0];
  const std::int64_t rows = gate.shape()[1];
  const std::int64_t row_bytes = gate.shape()[2];
  const std::int64_t n_in = in.shape()[1];
  const std::int64_t cols = in.shape()[2];
  const std::int64_t entries = tokens * slots;
  if (entries == 0) {
    return Status::ok();
  }
  const Workspace w = split(workspace, entries, experts);
  auto* out_data = static_cast<float*>(out.data());
  // ids_in gets each entry's row of `in` (token * n_in + slot % n_in); the rows of out of skipped
  // slots (ids of -1, which the routing never writes) would be zeroed.
  ggml_cuda_launch_mm_ids_helper(static_cast<const std::int32_t*>(ids.data()), w.ids_in, w.ids_out,
                                 w.tiles, static_cast<int>(experts), static_cast<int>(tokens),
                                 static_cast<int>(slots), static_cast<int>(n_in), kTokens,
                                 static_cast<int>(slots), static_cast<int>(n_in),
                                 /*write_inverse=*/false, out_data, static_cast<int>(rows), rows,
                                 slots * rows, backend.stream());
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  COOKILLM_RETURN_IF_ERROR(check_grid_x(w.tile_count));
  const dim3 grid(static_cast<unsigned>(w.tile_count),
                  static_cast<unsigned>((rows + kRows - 1) / kRows));
  iq1_m_experts_kernel<kGlu><<<grid, kThreads, 0, backend.stream()>>>(
      out_data, static_cast<const char*>(gate.data()),
      kGlu ? static_cast<const char*>(up.data()) : nullptr, static_cast<const float*>(in.data()),
      w.ids_in, w.ids_out, w.tiles, static_cast<int>(rows), static_cast<int>(cols), row_bytes);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace

std::int64_t iq1_m_experts_workspace_bytes(std::int64_t tokens, std::int64_t slots,
                                           std::int64_t experts) {
  const std::int64_t entries = tokens * slots;
  const auto int_bytes = static_cast<std::int64_t>(sizeof(std::int32_t));
  return aligned(entries * int_bytes) + aligned((entries + kTokens - 1) * int_bytes) +
         aligned(tile_count(entries, experts) *
                 static_cast<std::int64_t>(sizeof(ggml_cuda_mm_id_tile_spec)));
}

Status iq1_m_experts(CudaBackend& backend, const TensorView& out, const TensorView& weights,
                     const TensorView& in, const TensorView& ids, const TensorView& workspace) {
  return run<false>(backend, out, weights, TensorView(), in, ids, workspace);
}

Status iq1_m_experts_glu(CudaBackend& backend, const TensorView& out, const TensorView& gate,
                         const TensorView& up, const TensorView& in, const TensorView& ids,
                         const TensorView& workspace) {
  return run<true>(backend, out, gate, up, in, ids, workspace);
}

} // namespace cookillm::cuda
