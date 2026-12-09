// llama.cpp's flash attention (fattn.cu, third_party/ggml) on cookiLLM's tensors, with the mask
// llama.cpp's qwen4exp graph makes from the indexer's choice (build_qsa_sel at the commit in
// third_party/ggml/README.md): one F16 row per token over the cache's cells, 0 on the cells the
// token chose and -inf elsewhere. Here each row is made from qsa_select's list for the token, which
// holds the same cells as llama.cpp's top blocks and unfinished tail.
//
// The tensors are described to ggml_cuda_flash_attn_ext as build_attn_mha describes them: q as
// [dim, tokens, heads], k and v as views of the cache [dim, cells, kv_heads], the mask as
// [cells, tokens], and an F32 result [dim, heads, tokens], with op parameters scale, no ALiBi, no
// logit softcap, F32 accumulation and the selection size. The kernel, its launch and every choice
// it makes are llama.cpp's.

#include "core/cuda_check.hpp"
#include "kernels/attention_prefill_ggml.hpp"
#include "kernels/cuda/attention_prefill_ggml.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

#include <cuda_fp16.h>

// After cookiLLM's headers: the ggml headers define macros of their own.
#include "common.cuh"
#include "fattn.cuh"
#include "kernels/cuda/ggml_context.cuh"

namespace cookillm::cuda {
namespace {

using ggml_call::aligned;
using ggml_call::Context;

constexpr int kMaskThreads = 256;
// The widest tile of tokens times heads the MMA kernel takes (ncols1 * ncols2 in
// fattn-mma-f16.cuh), and the widest tile of tokens of its sparse gather.
constexpr std::int64_t kMaxTileColumns = 64;
constexpr std::int64_t kSparseTileTokens = 8;
// launch_fattn's sparse gather with one token per tile runs only up to this many tokens; above it
// the tile of kSparseTileTokens is preferred (ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1).
constexpr std::int64_t kSparseNarrowMaxTokens = 4;

// Row t of `mask`: -inf over the first `cells` cells, then 0 on each cell row t selected.
__global__ void selection_mask_kernel(__half* mask, const std::int32_t* selected,
                                      const std::int32_t* counts, std::int64_t width,
                                      std::int64_t cells) {
  const std::int64_t t = blockIdx.x;
  __half* row = mask + t * cells;
  const __half minus_infinity = __ushort_as_half(0xFC00);
  for (std::int64_t c = threadIdx.x; c < cells; c += blockDim.x) {
    row[c] = minus_infinity;
  }
  __syncthreads();
  const std::int32_t* chosen = selected + t * width;
  const std::int32_t count = counts[t];
  for (std::int32_t j = static_cast<std::int32_t>(threadIdx.x); j < count;
       j += static_cast<std::int32_t>(blockDim.x)) {
    row[chosen[j]] = __float2half(0.0f);
  }
}

// One view as ggml's ne and nb, innermost first: `ne` extents, `nb` strides in bytes.
void describe(ggml_tensor& t, ggml_type type, const void* data, const std::int64_t (&ne)[4],
              const std::size_t (&nb)[4]) {
  t.type = type;
  t.data = const_cast<void*>(data);
  for (int d = 0; d < 4; ++d) {
    t.ne[d] = ne[d];
    t.nb[d] = nb[d];
  }
}

} // namespace

bool attention_prefill_ggml_supported(std::int64_t heads, std::int64_t kv_heads, std::int64_t dim) {
  const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
  return GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && kv_heads > 0 &&
         heads % kv_heads == 0 && (dim == 64 || dim == 128 || dim == 256);
}

std::int64_t attention_prefill_ggml_workspace_bytes(const CudaBackend& backend, std::int64_t n,
                                                    std::int64_t dim, std::int64_t cells,
                                                    std::int64_t selection_max) {
  const std::int64_t mask = aligned(cells * n * static_cast<std::int64_t>(sizeof(__half)));
  // launch_fattn's one int allocation: the gathered cell lists of the sparse kernel, a list per
  // tile of tokens plus a count each, or the mask scan's last cell per tile of tokens.
  const std::int64_t wide_lists = (n + kSparseTileTokens - 1) / kSparseTileTokens;
  const std::int64_t wide = wide_lists * (std::min(cells, kSparseTileTokens * selection_max) + 1);
  const std::int64_t narrow =
      std::min(n, kSparseNarrowMaxTokens) * (std::min(cells, selection_max) + 1);
  const std::int64_t lists =
      aligned(std::max({wide, narrow, n}) * static_cast<std::int64_t>(sizeof(int)));
  // Its stream-k fixup: at most one CUDA block per resident slot of the device, each with a tile
  // of columns and (2 + dim / 2) float2 for each.
  const std::int64_t blocks = static_cast<std::int64_t>(backend.properties().multiprocessor_count) *
                              backend.properties().max_blocks_per_multiprocessor;
  const std::int64_t fixup =
      aligned(blocks * kMaxTileColumns * (2 + dim / 2) * static_cast<std::int64_t>(sizeof(float2)));
  return mask + lists + fixup;
}

Status attention_prefill_ggml(CudaBackend& backend, const TensorView& out, const TensorView& q,
                              const TensorView& k, const TensorView& v, std::int64_t cells,
                              const TensorView& selected, const TensorView& counts, float scale,
                              std::int64_t selection_max, const TensorView& workspace) {
  const std::int64_t n = q.shape()[0];
  const std::int64_t heads = q.shape()[1];
  const std::int64_t dim = q.shape()[2];
  const std::int64_t kv_heads = k.shape()[1];
  const std::int64_t width = selected.shape()[1];

  auto* mask = static_cast<__half*>(workspace.data());
  const std::int64_t mask_bytes = aligned(cells * n * static_cast<std::int64_t>(sizeof(__half)));
  selection_mask_kernel<<<static_cast<unsigned>(n), kMaskThreads, 0, backend.stream()>>>(
      mask, static_cast<const std::int32_t*>(selected.data()),
      static_cast<const std::int32_t*>(counts.data()), width, cells);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  TensorView pool;
  COOKILLM_ASSIGN_OR_RETURN(
      pool, TensorView::contiguous(static_cast<char*>(workspace.data()) + mask_bytes, DType::kU8,
                                   Dims({workspace.shape()[0] - mask_bytes}), Device::kCuda));

  const std::size_t f32 = sizeof(float);
  const std::size_t f16 = sizeof(__half);
  const auto un = static_cast<std::size_t>(n);
  const auto uheads = static_cast<std::size_t>(heads);
  const auto ukv_heads = static_cast<std::size_t>(kv_heads);
  const auto udim = static_cast<std::size_t>(dim);
  const auto ucells = static_cast<std::size_t>(cells);
  ggml_tensor tq = {};
  describe(tq, GGML_TYPE_F32, q.data(), {dim, n, heads, 1},
           {f32, uheads * udim * f32, udim * f32, un * uheads * udim * f32});
  ggml_tensor tk = {};
  describe(tk, GGML_TYPE_F16, k.data(), {dim, cells, kv_heads, 1},
           {f16, ukv_heads * udim * f16, udim * f16, ucells * ukv_heads * udim * f16});
  ggml_tensor tv = {};
  describe(tv, GGML_TYPE_F16, v.data(), {dim, cells, kv_heads, 1},
           {f16, ukv_heads * udim * f16, udim * f16, ucells * ukv_heads * udim * f16});
  ggml_tensor tmask = {};
  describe(tmask, GGML_TYPE_F16, mask, {cells, n, 1, 1},
           {f16, ucells * f16, un * ucells * f16, un * ucells * f16});
  ggml_tensor tout = {};
  describe(tout, GGML_TYPE_F32, out.data(), {dim, heads, n, 1},
           {f32, udim * f32, uheads * udim * f32, un * uheads * udim * f32});
  tout.op = GGML_OP_FLASH_ATTN_EXT;
  tout.src[0] = &tq;
  tout.src[1] = &tk;
  tout.src[2] = &tv;
  tout.src[3] = &tmask;
  const float params[3] = {scale, 0.0f, 0.0f};
  std::memcpy(tout.op_params, params, sizeof(params));
  tout.op_params[3] = GGML_PREC_F32;
  tout.op_params[4] = static_cast<std::int32_t>(selection_max);

  Context context(backend, pool);
  ggml_cuda_flash_attn_ext(context.ggml, &tout);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
