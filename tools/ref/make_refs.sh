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

layer=model.language_model.layers.0.mlp.down_proj
export CUDA_VISIBLE_DEVICES=
"$COOKILLM_REF_PYTHON" -I "$here/dequant_int4.py" "$COOKILLM_MODEL_DIR" "$layer" 0 64 \
  "$COOKILLM_REF_DIR/dequant_int4/$layer.rows0-64.npy"
"$COOKILLM_REF_PYTHON" -I "$here/dequant_int4.py" "$COOKILLM_MODEL_DIR" "$layer" 5056 64 \
  "$COOKILLM_REF_DIR/dequant_int4/$layer.rows5056-5120.npy"
