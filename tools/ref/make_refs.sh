#!/usr/bin/env bash
# Writes the reference tensors the reference and GPU tests compare against, on the CPU, with the
# interpreter named by COOKILLM_REF_PYTHON in host.env. Never uses the GPU.
#
# usage: tools/ref/make_refs.sh [host.env]
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
host_env=${1:-$here/../../host.env}
# shellcheck source=/dev/null
source "$host_env"
: "${COOKILLM_MODEL_DIR:?set in host.env}"
: "${COOKILLM_REF_DIR:?set in host.env}"
: "${COOKILLM_REF_PYTHON:?set in host.env}"

down_proj=model.language_model.layers.0.mlp.down_proj
export CUDA_VISIBLE_DEVICES=
"$COOKILLM_REF_PYTHON" -I "$here/dequant_int4.py" "$COOKILLM_MODEL_DIR" "$down_proj" 0 64 \
  "$COOKILLM_REF_DIR/dequant_int4/$down_proj.rows0-64.npy"
"$COOKILLM_REF_PYTHON" -I "$here/dequant_int4.py" "$COOKILLM_MODEL_DIR" "$down_proj" 5056 64 \
  "$COOKILLM_REF_DIR/dequant_int4/$down_proj.rows5056-5120.npy"

for layer in model.language_model.layers.0.mlp.down_proj model.language_model.layers.0.mlp.gate_proj; do
  "$COOKILLM_REF_PYTHON" -I "$here/int4_linear.py" "$COOKILLM_MODEL_DIR" "$layer" 256 \
    "$COOKILLM_REF_DIR/int4_linear"
  "$COOKILLM_REF_PYTHON" -I "$here/marlin_scales.py" "$COOKILLM_MODEL_DIR" "$layer" \
    "$COOKILLM_REF_DIR/marlin_scales/$layer.npy"
done

"$COOKILLM_REF_PYTHON" -I "$here/embedding.py" "$COOKILLM_MODEL_DIR" "$COOKILLM_REF_DIR/embedding"
"$COOKILLM_REF_PYTHON" -I "$here/norms.py" "$COOKILLM_MODEL_DIR" "$COOKILLM_REF_DIR/norms"
"$COOKILLM_REF_PYTHON" -I "$here/rope.py" "$COOKILLM_MODEL_DIR" "$COOKILLM_REF_DIR/rope"
"$COOKILLM_REF_PYTHON" -I "$here/ffn_block.py" "$COOKILLM_MODEL_DIR" 64 "$COOKILLM_REF_DIR/ffn_block"
"$COOKILLM_REF_PYTHON" -I "$here/full_attention.py" "$COOKILLM_MODEL_DIR" \
  model.language_model.layers.3.self_attn 40 "$COOKILLM_REF_DIR/full_attention"
"$COOKILLM_REF_PYTHON" -I "$here/gated_deltanet.py" "$COOKILLM_MODEL_DIR" \
  model.language_model.layers.0.linear_attn 256 "$COOKILLM_REF_DIR/gated_deltanet"
"$COOKILLM_REF_PYTHON" -I "$here/lm_head.py" "$COOKILLM_MODEL_DIR" 8 "$COOKILLM_REF_DIR/lm_head"

# GGUF block dequantization, when host.env names the GGUF checkpoint and gguf-py.
if [[ -n "${COOKILLM_GGUF_PATH:-}" && -n "${COOKILLM_GGUF_PY_DIR:-}" ]]; then
  "$COOKILLM_REF_PYTHON" -I "$here/dequant_gguf.py" "$COOKILLM_GGUF_PY_DIR" "$COOKILLM_GGUF_PATH" \
    "$COOKILLM_REF_DIR/dequant_gguf"
fi
