#!/usr/bin/env bash
# The perplexity gate for a change to the prompt path (decided in issue #56): cookillm-perplexity
# at prompt steps of 8, 64, 256, 1024 and 2048, each against llama.cpp on the GPU over the same
# positions, with llama.cpp on the CPU as the bar (ppl_compare.py --spread). 16K tokens, 4 chunks,
# q4_0 cache. The llama.cpp records are made once with tools/ref/perplexity_llamacpp.sh and
# reused. Nothing else should hold the GPU. Exits 1 when any step fails.
#
# usage: tools/golden/ppl_steps.sh <ids file> <cookillm build dir> <records dir> [host.env]
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
ids=$1; build=$2; records=$3
host_env=${4:-$here/../../host.env}
# shellcheck source=/dev/null
source "$host_env"
: "${COOKILLM_GGUF_PATH:?set in host.env}"
context=16384; chunks=4; kv=q4_0
mkdir -p "$records"

for device in gpu cpu; do
  ref=$records/llama-$kv-$device-$context.bin
  if [ ! -s "$ref" ]; then
    "$here/../ref/perplexity_llamacpp.sh" "$ids" $context $chunks 2048 $kv $device \
      "$(nproc)" "$ref" "$host_env"
  fi
done
files=()
for step in 8 64 256 1024 2048; do
  files+=("$records/cookillm-$kv-$context-s$step.bin")
  "$build/apps/cookillm-perplexity" --ids-file "$ids" --context $context --chunks $chunks \
    --kv $kv --step-tokens "$step" --out "${files[-1]}" \
    "$COOKILLM_GGUF_PATH" 2>&1 | tail -1
done
python3 "$here/ppl_compare.py" --spread "$records/llama-$kv-cpu-$context.bin" \
  "$records/llama-$kv-gpu-$context.bin" "${files[@]}"
