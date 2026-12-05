#include "core/cuda_check.hpp"
#include "kernels/cuda/int4_linear.hpp"
#include "kernels/cuda/marlin/marlin_gemm.hpp"
#include "kernels/cuda/marlin/marlin_repack.hpp"
#include "kernels/cuda/marlin/scale_layout.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace cookillm::cuda {
namespace {

constexpr int kTile = 32;

// [rows, cols] to [cols, rows], 32-bit words, through a padded shared tile so both the reads and
// the writes are coalesced.
__global__ void transpose_u32_kernel(std::uint32_t* __restrict__ out,
                                     const std::uint32_t* __restrict__ in, int rows, int cols) {
  __shared__ std::uint32_t tile[kTile][kTile + 1];
  const int col = blockIdx.x * kTile + threadIdx.x;
  for (int dy = threadIdx.y; dy < kTile; dy += blockDim.y) {
    const int row = blockIdx.y * kTile + dy;
    if (row < rows && col < cols) {
      tile[dy][threadIdx.x] = in[static_cast<std::int64_t>(row) * cols + col];
    }
  }
  __syncthreads();
  const int out_col = blockIdx.y * kTile + threadIdx.x;
  for (int dy = threadIdx.y; dy < kTile; dy += blockDim.y) {
    const int out_row = blockIdx.x * kTile + dy;
    if (out_row < cols && out_col < rows) {
      out[static_cast<std::int64_t>(out_row) * rows + out_col] = tile[threadIdx.x][dy];
    }
  }
}

// Checkpoint scales F16 [n, groups] to bf16 [groups, n] in Marlin's order.
__global__ void marlin_scales_kernel(__nv_bfloat16* __restrict__ out, const __half* __restrict__ in,
                                     std::int64_t n, std::int64_t groups) {
  const std::int64_t total = n * groups;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total; index += stride) {
    out[index] =
        __float2bfloat16_rn(__half2float(in[marlin_layout::scale_source(index, n, groups)]));
  }
}

Status invalid(const std::string& what) {
  return Status(StatusCode::kInvalidArgument, "int4_linear (cuda): " + what);
}

Result<Int4Linear> prepare_into(CudaBackend& backend, DeviceArena& arena, const TensorView& packed,
                                const TensorView& scales, int group_size) {
  const std::int64_t n = packed.shape()[0];
  const std::int64_t k = packed.shape()[1] * 8;
  const std::int64_t groups = k / group_size;
  if (group_size != 128) {
    return invalid("group_size " + std::to_string(group_size) + " is not built; only 128 is");
  }
  if (n % 64 != 0 || k % 128 != 0) {
    return invalid("out " + std::to_string(n) + " must be a multiple of 64 and in " +
                   std::to_string(k) + " of 128");
  }
  if (n > std::numeric_limits<int>::max() || k > std::numeric_limits<int>::max()) {
    return invalid("layer too large for 32-bit Marlin indexing");
  }

  Int4Linear result;
  result.in_features = k;
  result.out_features = n;
  result.group_size = group_size;

  void* weight = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(
      weight, arena.allocate(static_cast<std::size_t>(k / 16 * n * 2) * sizeof(std::uint32_t)));
  void* scale_out = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(scale_out, arena.allocate(static_cast<std::size_t>(groups * n) * 2));
  COOKILLM_ASSIGN_OR_RETURN(
      result.weight,
      TensorView::contiguous(weight, DType::kI32, Dims({k / 16, n * 2}), Device::kCuda));
  COOKILLM_ASSIGN_OR_RETURN(
      result.scales,
      TensorView::contiguous(scale_out, DType::kBF16, Dims({groups, n}), Device::kCuda));

  // The GPTQ-layout copy is only needed until the repack has read it. Work on the stream runs in
  // order, so memory given back here is not reused before the repack is done with it.
  const DeviceArena::Mark before_temporary = arena.mark();
  void* gptq = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(
      gptq, arena.allocate(static_cast<std::size_t>(k / 8 * n) * sizeof(std::uint32_t)));

  const int rows = static_cast<int>(n);
  const int cols = static_cast<int>(k / 8);
  const dim3 block(kTile, 8);
  const dim3 grid((cols + kTile - 1) / kTile, (rows + kTile - 1) / kTile);
  transpose_u32_kernel<<<grid, block, 0, backend.stream()>>>(
      static_cast<std::uint32_t*>(gptq), static_cast<const std::uint32_t*>(packed.data()), rows,
      cols);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());

  const Status repacked = marlin_detail::repack_gptq_int4(
      backend, static_cast<const std::uint32_t*>(gptq), static_cast<std::uint32_t*>(weight),
      static_cast<int>(k), static_cast<int>(n));
  COOKILLM_RETURN_IF_ERROR(arena.release_to(before_temporary));
  COOKILLM_RETURN_IF_ERROR(repacked);

  constexpr int kThreads = 256;
  const std::int64_t wanted = (groups * n + kThreads - 1) / kThreads;
  const int blocks = static_cast<int>(wanted < 65535 ? wanted : 65535);
  marlin_scales_kernel<<<blocks, kThreads, 0, backend.stream()>>>(
      static_cast<__nv_bfloat16*>(scale_out), static_cast<const __half*>(scales.data()), n, groups);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return result;
}

} // namespace

Result<Int4Linear> prepare_int4_linear(CudaBackend& backend, DeviceArena& arena,
                                       const TensorView& packed, const TensorView& scales,
                                       int group_size) {
  const DeviceArena::Mark start = arena.mark();
  Result<Int4Linear> prepared = prepare_into(backend, arena, packed, scales, group_size);
  if (!prepared.is_ok()) {
    // A failure leaves the arena as it was.
    COOKILLM_RETURN_IF_ERROR(arena.release_to(start));
  }
  return prepared;
}

Status int4_linear(CudaBackend& backend, const TensorView& out, const TensorView& in,
                   const Int4Linear& weights, DeviceArena& scratch) {
  const std::int64_t rows = in.shape()[0];
  if (rows == 0) {
    return Status::ok();
  }
  if (rows > std::numeric_limits<int>::max()) {
    return invalid("too many rows for 32-bit Marlin indexing");
  }
  const int m = static_cast<int>(rows);

  const DeviceArena::Mark before = scratch.mark();
  void* workspace = nullptr;
  COOKILLM_ASSIGN_OR_RETURN(workspace,
                            scratch.allocate(marlin_detail::gemm_workspace_bytes(backend, m)));
  marlin_detail::GemmArgs args;
  args.a = in.data();
  args.b = weights.weight.data();
  args.scales = weights.scales.data();
  args.c = out.data();
  args.workspace = workspace;
  args.m = m;
  args.n = static_cast<int>(weights.out_features);
  args.k = static_cast<int>(weights.in_features);
  const Status status = marlin_detail::marlin_gemm(backend, args);
  // Stream order keeps the workspace intact for the kernels just queued.
  COOKILLM_RETURN_IF_ERROR(scratch.release_to(before));
  return status;
}

} // namespace cookillm::cuda
