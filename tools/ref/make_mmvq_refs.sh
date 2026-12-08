#!/usr/bin/env bash
# Writes the references for ggml_matvec and ggml_matvec_experts: llama.cpp's own CUDA kernels on
# real GGUF rows (see mmvq_llamacpp.cpp). Unlike make_refs.sh this runs on the GPU, through the
# llama.cpp build in COOKILLM_LLAMA_CPP_DIR, so run it while nothing else holds the GPU.
#
# usage: tools/ref/make_mmvq_refs.sh [host.env]
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
host_env=${1:-$here/../../host.env}
# shellcheck source=/dev/null
source "$host_env"
: "${COOKILLM_GGUF_PATH:?set in host.env}"
: "${COOKILLM_REF_DIR:?set in host.env}"
: "${COOKILLM_LLAMA_CPP_DIR:?set in host.env}"
cuda_home=${CUDA_HOME:-/opt/cuda}

build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT
lib_dir=$COOKILLM_LLAMA_CPP_DIR/build/bin
c++ -std=c++17 -O2 -Wall -Wextra \
  -I"$COOKILLM_LLAMA_CPP_DIR/ggml/include" -I"$cuda_home/include" \
  "$here/mmvq_llamacpp.cpp" -o "$build_dir/mmvq_llamacpp" \
  -L"$lib_dir" -lggml -lggml-base -lggml-cuda -Wl,-rpath,"$lib_dir" \
  -L"$cuda_home/lib64" -lcudart

"$build_dir/mmvq_llamacpp" "$COOKILLM_GGUF_PATH" "$COOKILLM_REF_DIR/mmvq_llamacpp"
