// Launcher for Marlin's weight repack kernel, which is vendored unmodified from vLLM v0.28.0 in
// third_party/marlin/include/marlin/gptq_marlin_repack_kernel.cuh. It replaces vLLM's PyTorch entry
// point (gptq_marlin_repack) and supports only the configuration cookiLLM uses: 4-bit weights, no
// act-order permutation, 16-bit activations.

#include "core/cuda_check.hpp"
#include "kernels/cuda/marlin/marlin_repack.hpp"

#include <cstdint>
#include <marlin/gptq_marlin_repack_kernel.cuh>

namespace cookillm::cuda::marlin_detail {

Status repack_gptq_int4(const CudaBackend& backend, const std::uint32_t* gptq,
                        std::uint32_t* marlin_out, int size_k, int size_n) {
  constexpr int kNumBits = 4;
  auto* kernel = ::marlin::gptq_marlin_repack_kernel<::marlin::repack_threads, kNumBits,
                                                     /*has_perm=*/false, /*is_a_8bit=*/false>;
  // As in vLLM: one block per SM, each taking a run of k tiles, with the whole opt-in shared
  // memory for the copy pipeline.
  const int max_shared = backend.properties().max_shared_memory_per_block_optin;
  COOKILLM_CUDA_RETURN_IF_ERROR(
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, max_shared));
  kernel<<<backend.properties().multiprocessor_count, ::marlin::repack_threads, max_shared,
           backend.stream()>>>(gptq, /*perm_ptr=*/nullptr, marlin_out, size_k, size_n);
  COOKILLM_CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::ok();
}

} // namespace cookillm::cuda::marlin_detail
