# Marlin, as carried in vLLM

The mixed-precision GEMM kernel cookiLLM uses for int4 weights with bf16 activations.

Source: vLLM v0.28.0, commit 2cf0a6915ce544dc493a0990f2ea38d81601128a
(https://github.com/vllm-project/vllm). Marlin itself is by Elias Frantar
(https://github.com/IST-DASLab/marlin), modified by Neural Magic and the vLLM contributors.
Licensed under the Apache License 2.0, copied here as LICENSE.

Copied unmodified, except for one change listed below:

| Here | In vLLM |
|---|---|
| include/marlin/marlin.cuh | csrc/libtorch_stable/quantization/marlin/marlin.cuh |
| include/marlin/marlin_dtypes.cuh | csrc/libtorch_stable/quantization/marlin/marlin_dtypes.cuh |
| include/marlin/marlin_mma.h | csrc/libtorch_stable/quantization/marlin/marlin_mma.h |
| include/marlin/dequant.h | csrc/libtorch_stable/quantization/marlin/dequant.h |
| include/marlin/marlin_template.h | csrc/libtorch_stable/quantization/marlin/marlin_template.h |
| include/marlin/kernel.h | csrc/libtorch_stable/quantization/marlin/kernel.h |
| include/core/scalar_type.hpp | csrc/core/scalar_type.hpp |
| include/marlin/gptq_marlin_repack_kernel.cuh | lines 12 to 270 of csrc/libtorch_stable/quantization/marlin/gptq_marlin_repack.cu (the kernel template only; a three-line header comment and include are added at the top) |

Changed here: include/marlin/marlin_template.h has a `__syncthreads()` before
`thread_block_reduce()` at the end of a slice, marked with a "cookiLLM:" comment. The reduction
buffer sh_red aliases the B pipeline buffer sh_b, and the main loop's last
`fetch_to_registers(k + 1, ...)` reads sh_b after the last barrier, so one warp's reduction writes
raced another warp's look-ahead read (compute-sanitizer racecheck, issue #13). The read is
discarded, so results are unchanged; the barrier orders the accesses. vLLM main still has the
same code as of 2026-12-07. Carry the change forward when updating.

Added here: shim/torch/headeronly/util/Exception.h, which supplies the STD_TORCH_CHECK macro
scalar_type.hpp expects without depending on PyTorch.

Adapted into cookiLLM's own sources, with a header naming the origin in each file:

- src/kernels/cuda/marlin/marlin_repack.cu: the launcher for the repack kernel, in place of
  gptq_marlin_repack() in gptq_marlin_repack.cu, taking raw pointers instead of torch tensors.
- src/kernels/cuda/marlin/marlin_gemm.cu: the launch-configuration logic from marlin.cu
  (determine_exec_config, marlin_mm), cut down to the case cookiLLM uses: bf16 activations and
  scales, uint4b8 weights, grouped scales, no act-order, no zero points, no bias.
- src/kernels/cuda/marlin/marlin_kernels_*.cu: explicit instantiations of the kernel template for
  that case, equivalent to what vLLM's generate_kernels.py emits for it.
- src/kernels/cuda/marlin/scale_layout.hpp: the scale permutation from vLLM's
  marlin_permute_scales() in vllm/model_executor/layers/quantization/utils/marlin_utils.py.

Build flags: the Marlin sources are compiled with --expt-relaxed-constexpr and
-static-global-template-stub=false, as vLLM compiles them (see CMakeLists.txt here).

To update, copy the same files from a newer vLLM tag, keep the shim, reapply the change above if
upstream has not made it, and rebuild the gpu preset.
