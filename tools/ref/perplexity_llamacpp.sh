#!/usr/bin/env bash
# Builds perplexity_llamacpp.cpp against the llama.cpp build in COOKILLM_LLAMA_CPP_DIR and runs it.
# Nothing else should hold the GPU for a gpu run.
#
# usage: tools/ref/perplexity_llamacpp.sh <ids file> <n_ctx> <chunks> <ubatch> f16|q4_0 gpu|cpu
#                                         <threads> <out file> [host.env]
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
host_env=${9:-$here/../../host.env}
# shellcheck source=/dev/null
source "$host_env"
: "${COOKILLM_GGUF_PATH:?set in host.env}"
: "${COOKILLM_LLAMA_CPP_DIR:?set in host.env}"

build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT
lib_dir=$COOKILLM_LLAMA_CPP_DIR/build/bin
c++ -std=c++17 -O2 -Wall -Wextra \
  -I"$COOKILLM_LLAMA_CPP_DIR/include" -I"$COOKILLM_LLAMA_CPP_DIR/ggml/include" \
  "$here/perplexity_llamacpp.cpp" -o "$build_dir/perplexity_llamacpp" \
  -L"$lib_dir" -lllama -lggml -lggml-base -Wl,-rpath,"$lib_dir" -pthread

"$build_dir/perplexity_llamacpp" "$COOKILLM_GGUF_PATH" "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8"
