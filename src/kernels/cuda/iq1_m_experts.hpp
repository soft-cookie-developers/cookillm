#pragma once

// Products of IQ1_M expert weights with more tokens than ggml_matvec_experts takes, the prompt
// steps of a mixture-of-experts layer. llama.cpp has no quantized matrix kernel for IQ1_M: it
// copies the expert ids to the host, then multiplies each expert's tokens with cuBLAS on f16
// copies of the weights. A host copy cannot be recorded in a CUDA graph, so this is cookiLLM's
// own kernel with the same arithmetic inputs and no host round trip:
//
//   - the tokens are sorted by expert on the device, by llama.cpp's mm_ids_helper (as its MMQ
//     sorts them), into tiles of one expert and up to 64 tokens;
//   - each tile dequantizes its expert's weights to f16 in shared memory, rounded as llama.cpp's
//     dequantize_block_iq1_m<half> rounds them, and converts the activations to f16;
//   - tensor cores multiply them with float accumulation (llama.cpp's cuBLAS call accumulates in
//     f16 on this device), and the results are scattered to each token's slot.
//
// Arguments are already checked by kernels/ggml_matmul.cpp.

#include "core/cuda_backend.hpp"
#include "core/status.hpp"
#include "core/tensor_view.hpp"

#include <cstdint>

namespace cookillm::cuda {

// Bytes of the workspace both products take: the id maps and the tile list.
std::int64_t iq1_m_experts_workspace_bytes(std::int64_t tokens, std::int64_t slots,
                                           std::int64_t experts);

// out[t][s] = weights[ids[t][s]] times in[t][s % n_in], as ggml_matmul_experts.
Status iq1_m_experts(CudaBackend& backend, const TensorView& out, const TensorView& weights,
                     const TensorView& in, const TensorView& ids, const TensorView& workspace);

// out[t][s] = up * silu(gate) of the experts ids[t][s] chooses, both products in one pass.
Status iq1_m_experts_glu(CudaBackend& backend, const TensorView& out, const TensorView& gate,
                         const TensorView& up, const TensorView& in, const TensorView& ids,
                         const TensorView& workspace);

} // namespace cookillm::cuda
