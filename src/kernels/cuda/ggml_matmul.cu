// Launching llama.cpp's matrix kernels (third_party/ggml) on cookiLLM's tensors. The choice of
// kernel and of fusing the gate and up products is llama.cpp's, from ggml_cuda_mul_mat and
// ggml_cuda_mul_mat_id in ggml-cuda.cu and ggml_cuda_should_fuse_mul_mat_q in fusion.cu at the
// commit in third_party/ggml/README.md, cut down to block-quantized weights and float32
// activations: there the products this API takes go to few-row MMQ or MMQ. The kernels, their
// launchers and their own decisions (tile sizes, stream-k) run unmodified.
//
// llama.cpp's entry points take ggml_tensor descriptions and a backend context. Each call here
// describes the views as ggml tensors, the weights in cookillm_ggml_weights_buffer() as llama.cpp's
// weights are in a weights buffer, and lends a context this backend's stream and a pool that
// hands out the caller's workspace.

#include "core/cuda_check.hpp"
#include "kernels/cuda/ggml_matmul.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>

// After cookiLLM's headers: the ggml headers define macros of their own.
#include "common.cuh"
#include "ggml_runtime.hpp"
#include "mmq-few.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "unary.cuh"

namespace cookillm::cuda {
namespace {

constexpr std::int64_t kAlign = 256;
// mmq-few.cu's MMQ_FEW_MAX_NCG, private to that file: few-row MMQ takes at most 3 groups of
// MMQ_FEW_NCOLS columns.
constexpr std::int64_t kFewMaxColumnGroups = 3;

std::int64_t aligned(std::int64_t bytes) {
  return (bytes + kAlign - 1) / kAlign * kAlign;
}

// The memory ggml-cuda allocates from its pool during one call, handed out from the caller's
// workspace in order. Nothing is reused within a call; the workspace is free again once the work
// queued on the stream has read it, as for any of cookiLLM's scratch memory.
class WorkspacePool final : public ggml_cuda_pool {
public:
  WorkspacePool(void* data, std::size_t bytes) : data_(static_cast<char*>(data)), bytes_(bytes) {}

  void* alloc(std::size_t size, std::size_t* actual_size) override {
    const std::size_t at = static_cast<std::size_t>(aligned(static_cast<std::int64_t>(used_)));
    if (at + size > bytes_) {
      // The workspace functions below bound every allocation, so this is a bug in them.
      GGML_ABORT("ggml_matmul: a workspace of %zu bytes is too small for %zu more", bytes_, size);
    }
    used_ = at + size;
    *actual_size = size;
    return data_ + at;
  }

  void free(void* ptr, std::size_t size) override {
    (void)ptr;
    (void)size;
  }

private:
  char* data_;
  std::size_t bytes_;
  std::size_t used_ = 0;
};

// A ggml-cuda context for one call on `backend`'s stream with `workspace` as its pool. The
// context's destructor (the shim's) leaves the stream alone.
struct Context {
  Context(CudaBackend& backend, const TensorView& workspace) : ggml(ggml_cuda_get_device()) {
    ggml.streams[ggml.device][0] = backend.stream();
    ggml.pools[ggml.device][0] = std::make_unique<WorkspacePool>(
        workspace.data(), static_cast<std::size_t>(workspace.numel()));
  }

  ggml_backend_cuda_context ggml;
};

int compute_capability() {
  return ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
}

ggml_type to_ggml(GgmlType type) {
  return static_cast<ggml_type>(type);
}

// Weights U8 [rows, row_bytes] or [experts, rows, row_bytes] of `type`, rows of `cols` values.
ggml_tensor weights_tensor(const TensorView& weights, GgmlType type, std::int64_t cols) {
  ggml_tensor t = {};
  const bool experts = weights.rank() == 3;
  const std::int64_t rows = weights.shape()[experts ? 1 : 0];
  const std::int64_t row_bytes = weights.shape()[experts ? 2 : 1];
  t.type = to_ggml(type);
  t.buffer = cookillm_ggml_weights_buffer();
  t.data = weights.data();
  t.ne[0] = cols;
  t.ne[1] = rows;
  t.ne[2] = experts ? weights.shape()[0] : 1;
  t.ne[3] = 1;
  t.nb[0] = ggml_type_size(t.type);
  t.nb[1] = static_cast<std::size_t>(row_bytes);
  t.nb[2] = t.nb[1] * static_cast<std::size_t>(rows);
  t.nb[3] = t.nb[2] * static_cast<std::size_t>(t.ne[2]);
  return t;
}

// An F32 or I32 view of rank 2 or 3 whose last dimension is adjacent, as ggml's ne and nb: ggml
// lists dimensions innermost first.
ggml_tensor plain_tensor(const TensorView& view, ggml_type type) {
  ggml_tensor t = {};
  t.type = type;
  t.data = view.data();
  const int rank = view.rank();
  const std::size_t element = ggml_type_size(type);
  for (int d = 0; d < 4; ++d) {
    const int dim = rank - 1 - d;
    t.ne[d] = dim >= 0 ? view.shape()[dim] : 1;
    t.nb[d] = dim >= 0 ? static_cast<std::size_t>(view.strides()[dim]) * element
                       : t.nb[d - 1] * static_cast<std::size_t>(t.ne[d - 1]);
  }
  return t;
}

// The tensors of one product: weights (or up weights) src0, activations src1, expert ids and the
// output, whose op is the one llama.cpp's graph has for it. The output refers to the others, so a
// Product stays where it was made. An empty `out` describes the output by its op alone, for the
// dispatch decisions that read nothing else of it.
struct Product {
  Product(const TensorView& out, const TensorView& weights, GgmlType type, const TensorView& in,
          const TensorView& ids)
      : src0(weights_tensor(weights, type, in.shape()[in.rank() - 1])),
        src1(plain_tensor(in, GGML_TYPE_F32)), has_ids(ids.rank() != 0) {
    dst = out.rank() != 0 ? plain_tensor(out, GGML_TYPE_F32) : ggml_tensor{};
    dst.type = GGML_TYPE_F32;
    dst.op = has_ids ? GGML_OP_MUL_MAT_ID : GGML_OP_MUL_MAT;
    dst.src[0] = &src0;
    dst.src[1] = &src1;
    if (has_ids) {
      this->ids = plain_tensor(ids, GGML_TYPE_I32);
      dst.src[2] = &this->ids;
    }
  }
  Product(const Product&) = delete;
  Product& operator=(const Product&) = delete;

  ggml_tensor src0;
  ggml_tensor src1;
  ggml_tensor ids = {};
  ggml_tensor dst;
  bool has_ids = false;
};

// The fused gate/up/SwiGLU arguments as fusion.cu builds them from llama.cpp's graph, where the
// GLU is ggml_swiglu_split(gate, up) with no limit.
ggml_cuda_mm_fusion_args_host swiglu_fusion(const ggml_tensor* gate) {
  ggml_cuda_mm_fusion_args_host fusion = {};
  fusion.gate = gate;
  fusion.glu_op = GGML_GLU_OP_SWIGLU;
  fusion.glu_limit = 0.0f;
  fusion.prec_src1 = GGML_PREC_UNDEFINED;
  return fusion;
}

Status no_matrix_kernel(GgmlType type) {
  return Status(StatusCode::kInvalidArgument, "ggml_matmul: llama.cpp runs no MMQ for " +
                                                  std::string(ggml_type_name(type)) +
                                                  " on this device");
}

// Bytes of the q8_1 MMQ form of `rows` activation rows of `cols` values that ggml_cuda_mul_mat_q
// allocates: rows padded to MATRIX_ROW_PADDING values, and room for a tile of up to 128 more
// columns read in chunks of up to 256 threads.
std::int64_t mmq_activation_bytes(std::int64_t rows, std::int64_t cols) {
  const std::int64_t padded =
      (cols + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING * MATRIX_ROW_PADDING;
  const std::int64_t block = sizeof(block_q8_1_mmq);
  return aligned(rows * padded / QK8_1_MMQ * block + 128 * block + 256 * sizeof(int));
}

// Bytes of the stream-k fixup buffer: a tile of at most 128 by 128 floats per CUDA block, with at
// most one block per multiprocessor when it is needed.
std::int64_t fixup_bytes(const CudaBackend& backend) {
  return aligned(static_cast<std::int64_t>(backend.properties().multiprocessor_count) * 128 * 128 *
                 sizeof(float));
}

// unary_gated_op_kernel of llama.cpp's unary.cu for SWIGLU on contiguous F32 values.
__global__ void swiglu_kernel(float* out, const float* gate, const float* up, std::int64_t count) {
  const std::int64_t i = static_cast<std::int64_t>(blockDim.x) * blockIdx.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  out[i] = ggml_cuda_op_silu_single(gate[i]) * up[i];
}

} // namespace

std::int64_t ggml_matmul_workspace_bytes(const CudaBackend& backend, GgmlType type, std::int64_t n,
                                         std::int64_t rows, std::int64_t cols) {
  (void)type;
  (void)rows;
  const std::int64_t units = cols / QK_K;
  const std::int64_t few = aligned(units * kFewMaxColumnGroups * MMQ_FEW_Q8_1_INT4 * sizeof(int4));
  return mmq_activation_bytes(n, cols) + fixup_bytes(backend) + few;
}

std::int64_t ggml_matmul_experts_workspace_bytes(const CudaBackend& backend, GgmlType type,
                                                 std::int64_t tokens, std::int64_t slots,
                                                 std::int64_t experts, std::int64_t rows,
                                                 std::int64_t cols) {
  (void)type;
  (void)rows;
  const std::int64_t entries = tokens * slots;
  const std::int64_t units = cols / QK_K;
  // ggml_cuda_mul_mat_q: the id maps, the tile list (tiles of at least 8 columns), activations.
  const std::int64_t mmq =
      aligned(entries * sizeof(std::int32_t)) + aligned((entries + 127) * sizeof(std::int32_t)) +
      aligned(((entries + 7) / 8 + experts) * sizeof(ggml_cuda_mm_id_tile_spec)) +
      mmq_activation_bytes(entries, cols) + fixup_bytes(backend);
  // ggml_cuda_mul_mat_q_few: at most one pair of an expert and a column group per entry.
  const std::int64_t few = aligned(entries * MMQ_FEW_PAIR_INTS * sizeof(int)) +
                           aligned(entries * units * MMQ_FEW_Q8_1_INT4 * sizeof(int4));
  return std::max(mmq, few);
}

bool ggml_matmul_fuses_glu(const TensorView& gate, GgmlType type, const TensorView& in) {
  const std::int64_t n = in.shape()[0];
  const std::int64_t rows = gate.shape()[0];
  const int cc = compute_capability();
  const ggml_type t = to_ggml(type);
  if (!ggml_cuda_mmq_fusion_supported(t) || ggml_cuda_mmq_needs_fallback(rows) ||
      !turing_mma_available(cc)) {
    return false;
  }
  // ggml_cuda_mul_mat takes these columns with few-row MMQ, which llama.cpp does not fuse.
  const Product p(TensorView(), gate, type, in, TensorView());
  if (ggml_cuda_should_use_mmq_few(&p.src0, &p.src1, nullptr, &p.dst, cc) ||
      !ggml_cuda_should_use_mmq(t, cc, n, 0)) {
    return false;
  }
  return ggml_cuda_mmq_fusion_is_efficient(t, GGML_PREC_UNDEFINED, rows, n, 1,
                                           ggml_cuda_get_device());
}

bool ggml_matmul_experts_fuses_glu(const TensorView& gate, GgmlType type, const TensorView& in,
                                   const TensorView& ids) {
  const std::int64_t tokens = ids.shape()[0];
  const std::int64_t experts = gate.shape()[0];
  const std::int64_t rows = gate.shape()[1];
  const int cc = compute_capability();
  const ggml_type t = to_ggml(type);
  (void)in;
  if (!ggml_cuda_mmq_fusion_supported(t) || ggml_cuda_mmq_needs_fallback(rows) ||
      !turing_mma_available(cc) || !ggml_cuda_should_use_mmq(t, cc, tokens, experts)) {
    return false;
  }
  return ggml_cuda_mmq_fusion_is_efficient(t, GGML_PREC_UNDEFINED, rows, tokens, experts,
                                           ggml_cuda_get_device());
}

Status ggml_matmul(CudaBackend& backend, const TensorView& out, const TensorView& weights,
                   GgmlType type, const TensorView& in, const TensorView& workspace) {
  Product p(out, weights, type, in, TensorView());
  const int cc = compute_capability();
  Context context(backend, workspace);
  if (ggml_cuda_should_use_mmq_few(&p.src0, &p.src1, nullptr, &p.dst, cc)) {
    ggml_cuda_mul_mat_q_few(context.ggml, &p.src0, &p.src1, nullptr, &p.dst);
  } else if (ggml_cuda_should_use_mmq(to_ggml(type), cc, in.shape()[0], 0)) {
    ggml_cuda_mul_mat_q(context.ggml, &p.src0, &p.src1, nullptr, &p.dst);
  } else {
    return no_matrix_kernel(type);
  }
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status ggml_matmul_glu(CudaBackend& backend, const TensorView& out, const TensorView& gate,
                       const TensorView& up, GgmlType type, const TensorView& in,
                       const TensorView& workspace) {
  // fusion.cu passes the up weights as src0 and the gate weights in the fusion arguments.
  Product p(out, up, type, in, TensorView());
  p.dst.op = GGML_OP_GLU;
  const ggml_tensor gate_tensor = weights_tensor(gate, type, p.src0.ne[0]);
  const ggml_cuda_mm_fusion_args_host fusion = swiglu_fusion(&gate_tensor);
  Context context(backend, workspace);
  ggml_cuda_mul_mat_q(context.ggml, &p.src0, &p.src1, nullptr, &p.dst, &fusion);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status ggml_matmul_experts(CudaBackend& backend, const TensorView& out, const TensorView& weights,
                           GgmlType type, const TensorView& in, const TensorView& ids,
                           const TensorView& workspace) {
  Product p(out, weights, type, in, ids);
  const int cc = compute_capability();
  Context context(backend, workspace);
  if (ggml_cuda_should_use_mmq_few(&p.src0, &p.src1, &p.ids, &p.dst, cc)) {
    ggml_cuda_mul_mat_q_few(context.ggml, &p.src0, &p.src1, &p.ids, &p.dst);
  } else if (ggml_cuda_should_use_mmq(to_ggml(type), cc, ids.shape()[0], weights.shape()[0])) {
    ggml_cuda_mul_mat_q(context.ggml, &p.src0, &p.src1, &p.ids, &p.dst);
  } else {
    return no_matrix_kernel(type);
  }
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status ggml_matmul_experts_glu(CudaBackend& backend, const TensorView& out, const TensorView& gate,
                               const TensorView& up, GgmlType type, const TensorView& in,
                               const TensorView& ids, const TensorView& workspace) {
  Product p(out, up, type, in, ids);
  p.dst.op = GGML_OP_GLU;
  const ggml_tensor gate_tensor = weights_tensor(gate, type, p.src0.ne[0]);
  const ggml_cuda_mm_fusion_args_host fusion = swiglu_fusion(&gate_tensor);
  Context context(backend, workspace);
  ggml_cuda_mul_mat_q(context.ggml, &p.src0, &p.src1, &p.ids, &p.dst, &fusion);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

Status ggml_swiglu(CudaBackend& backend, const TensorView& out, const TensorView& gate,
                   const TensorView& up) {
  const std::int64_t count = out.numel();
  if (count == 0) {
    return Status::ok();
  }
  constexpr int kThreads = CUDA_GLU_BLOCK_SIZE;
  const auto blocks = static_cast<unsigned>((count + kThreads - 1) / kThreads);
  swiglu_kernel<<<blocks, kThreads, 0, backend.stream()>>>(
      static_cast<float*>(out.data()), static_cast<const float*>(gate.data()),
      static_cast<const float*>(up.data()), count);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda
