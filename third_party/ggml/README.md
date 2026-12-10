# ggml, from llama.cpp

Block layouts, lookup tables and quantized kernels for the weight formats GGUF files use.

Source: llama.cpp commit 7c02357ab206c079d3aa1a7b58fb8319126ac7c4
(https://github.com/ggml-org/llama.cpp). Copyright (c) 2023-2026 The ggml authors. Licensed under
the MIT License, copied here as LICENSE.

Copied unmodified:

| Here | In llama.cpp |
|---|---|
| include/ggml/ggml-common.h | ggml/src/ggml-common.h |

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
