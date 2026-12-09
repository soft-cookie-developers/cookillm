# ggml, from llama.cpp

Block layouts, lookup tables and quantized kernels for the weight formats GGUF files use,
llama.cpp's CUDA matrix kernels (MMQ) for products with more columns than a matrix-vector kernel
takes, its chunked gated delta rule for prompt runs, and its flash attention, which cookiLLM keeps
as the reference and fallback for its own prompt attention.

Source: llama.cpp commit 7c02357ab206c079d3aa1a7b58fb8319126ac7c4
(https://github.com/ggml-org/llama.cpp). Copyright (c) 2023-2026 The ggml authors. Licensed under
the MIT License, copied here as LICENSE.

Copied unmodified:

| Here | In llama.cpp |
|---|---|
| include/ggml/ggml-common.h | ggml/src/ggml-common.h |
| upstream/include/{ggml.h, ggml-alloc.h, ggml-backend.h, ggml-cuda.h, gguf.h} | ggml/include/ (same names) |
| upstream/src/{ggml-impl.h, ggml-common.h} | ggml/src/ (same names) |
| upstream/src/ggml-cuda/{common.cuh, convert.cuh, cp-async.cuh, mma.cuh, mmvq.cuh, unary.cuh, vecdotq.cuh} | ggml/src/ggml-cuda/ (same names) |
| upstream/src/ggml-cuda/{mmid.cu, mmid.cuh, mmq.cu, mmq.cuh, mmq-few.cu, mmq-few.cuh, mmq-load-tiles.cuh, mmq-vec-dot.cuh, mmq-config-*.cuh, quantize.cu, quantize.cuh} | ggml/src/ggml-cuda/ (same names) |
| upstream/src/ggml-cuda/{gated-delta-net-mma.cu, gated-delta-net-mma.cuh} | ggml/src/ggml-cuda/ (same names) |
| upstream/src/ggml-cuda/{fattn.cu, fattn.cuh, fattn-common.cuh, fattn-mma-f16.cuh, fattn-tile.cu, fattn-tile.cuh, fattn-vec.cuh, convert.cu, dequantize.cuh} | ggml/src/ggml-cuda/ (same names) |
| upstream/src/ggml-cuda/vendors/cuda.h | ggml/src/ggml-cuda/vendors/cuda.h |
| upstream/src/ggml-cuda/template-instances/mmq-instance-*.cu (22 files) | ggml/src/ggml-cuda/template-instances/ (same names) |
| upstream/src/ggml-cuda/template-instances/fattn-mma-f16-instance-f16-f16-*.cu (21 files), fattn-tile-instance-f16-f16-*.cu (12 files), fattn-vec-instance-f16-f16.cu | ggml/src/ggml-cuda/template-instances/ (same names) |

The upstream/ tree is the include closure of mmq.cu, mmq-few.cu, mmid.cu, quantize.cu,
gated-delta-net-mma.cu, fattn.cu, fattn-tile.cu and convert.cu (as `nvcc -M` lists it), kept in
llama.cpp's layout so its relative includes resolve. CMakeLists.txt here builds those files and the
instances into the static library cookillm_ggml_cuda, compiled with -use_fast_math and
-extended-lambda as llama.cpp compiles them. Flash attention is built for an F16 cache only:
GGML_CUDA_FA_QUANTS and the GGML_CUDA_FA_* switches are set as llama.cpp sets them for that pair,
and only the F16 instances are vendored.

Added here, in shim/, are the pieces of ggml.c, ggml-backend and ggml-cuda.cu those files call,
without the rest of the backend:

- ggml_abort.cpp: ggml_abort, which GGML_ABORT and GGML_ASSERT call, printing the message and
  aborting. Its own host library (cookillm_ggml_abort), since the vendored llama.cpp tokenizer
  (third_party/llama) calls it too and is built without CUDA.
- ggml_cuda_runtime.cu: ggml_cuda_info() built from cudaGetDeviceProperties, device selection,
  error reporting, the context constructor, the PDL check, and get_mmvq_mmid_max_batch for NVIDIA
  GPUs (its tables copied from mmvq.cu). There is no memory pool: the caller installs one.
- ggml_runtime.cu and ggml_runtime.hpp: type sizes and names for the block types cookiLLM loads, the tensor
  shape helpers (ggml_nbytes, ggml_is_contiguous and the like), logging to stderr, and a sentinel
  weights buffer so llama.cpp's padding checks see cookiLLM's weights as weight buffers.

The library takes about 100 s to build at -j16 (about 18 minutes of CPU) and is about 105 MB.

Adapted into cookiLLM's own sources, with a header naming the origin in each file:

- src/kernels/host/ggml_dequant.cpp: the dequantize_row_* functions of ggml/src/ggml-quants.c for
  Q8_0, Q4_K, Q5_K, Q6_K, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS, with the same
  arithmetic in the same order.
- src/kernels/cuda/ggml_dequant.cu: the device dequantize functions of
  ggml/src/ggml-cuda/dequantize.cuh and the launch shapes of convert.cu for the same types, with
  the output fixed to float. Q4_K and Q5_K write d * q - m as an explicit __fmaf_rn, which is what
  llama.cpp's own build compiles those lines to.
- src/kernels/cuda/ggml/ggml_common.cuh: get_scale_min_k4 from ggml/src/ggml-cuda/dequantize.cuh.
- src/kernels/cuda/ggml/vecdotq.cuh: the vec_dot functions of ggml/src/ggml-cuda/vecdotq.cuh for
  the same types, copied unchanged, with the helpers they use (get_int_b2, get_int_b4,
  get_int_from_table_16, unpack_ksigns, the dp4a wrapper) and the per-type constants of
  ggml/src/ggml-cuda/common.cuh.
- src/kernels/cuda/ggml_matvec.cu: quantize_q8_1 from ggml/src/ggml-cuda/quantize.cu and
  mul_mat_vec_q and mul_mat_vec_q_moe from ggml/src/ggml-cuda/mmvq.cu, with the launch shapes
  mmvq.cu picks on compute capability 8.6, compiled with -use_fast_math as llama.cpp compiles them.
  Fused gates, biases and scales and the other GPUs' tables are left out, and rows past the end of
  the matrix are neither read nor written.
- src/kernels/cuda/ggml_matmul.cu: the choice among few-row MMQ, MMQ and the fused gate and up MMQ
  that ggml_cuda_mul_mat, ggml_cuda_mul_mat_id and ggml_cuda_should_fuse_mul_mat_q (static in
  ggml-cuda.cu and fusion.cu) make, re-expressed over ggml_tensor descriptors of cookiLLM's
  tensors, then the vendored entry points called as they are. The SwiGLU after an unfused pair is
  unary_gated_op_kernel of unary.cu for contiguous floats.
- src/kernels/cuda/gated_delta_chunked.cu: the inputs llama.cpp's qwen4exp graph computes for its
  gated delta rule (the l2 norm of q and k as rms_norm and scale of norm.cu, sigmoid, and the
  softplus gate of unary.cu and binbcast.cu) in one kernel with the same arithmetic, then
  ggml_cuda_gdn_mma_launch called as it is, on a copy of the sequence's state as llama.cpp's
  graph copies it.
- src/kernels/cuda/attention_prefill_ggml.cu: the F16 mask llama.cpp's qwen4exp graph builds from
  its indexer's choice (build_qsa_sel), made from qsa_select's lists, and ggml_cuda_flash_attn_ext
  called as build_attn_mha calls it, through the context and workspace pool of
  src/kernels/cuda/ggml_context.cuh.

To update, copy the files above from a newer llama.cpp commit (rerun `nvcc -M` on the
sources for new includes), keep the shim in step with what they call, and rerun the references
(tools/ref/make_mmq_refs.sh, tools/ref/make_gdn_refs.sh) and the gpu tests.
