#!/usr/bin/env bash
# The needle test of issue #53: every prompt make_prompts.py wrote, through cookillm-generate and
# through llama.cpp (generate_llamacpp.cpp), both greedy on a q4_0 cache. Answers are reused on a
# rerun. Nothing else should hold the GPU.
#
# usage: tools/needle/run.sh <prompt dir> <answers dir> <cookillm build dir> [host.env]
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
prompts=$1; answers=$2; build=$3
host_env=${4:-$here/../../host.env}
# shellcheck source=/dev/null
source "$host_env"
: "${COOKILLM_GGUF_PATH:?set in host.env}"
: "${COOKILLM_LLAMA_CPP_DIR:?set in host.env}"
new_tokens=256
ubatch=512

tools=$(mktemp -d)
trap 'rm -rf "$tools"' EXIT
lib_dir=$COOKILLM_LLAMA_CPP_DIR/build/bin
for tool in generate_llamacpp detok_llamacpp; do
  c++ -std=c++17 -O2 -Wall -Wextra \
    -I"$COOKILLM_LLAMA_CPP_DIR/include" -I"$COOKILLM_LLAMA_CPP_DIR/ggml/include" \
    "$here/$tool.cpp" -o "$tools/$tool" \
    -L"$lib_dir" -lllama -lggml -lggml-base -Wl,-rpath,"$lib_dir"
done

mkdir -p "$answers"
for ids in "$prompts"/*.ids; do
  name=$(basename "$ids" .ids)
  count=$(wc -w < "$ids")
  for engine in cookillm llamacpp; do
    out=$answers/$name.$engine
    [ -s "$out.txt" ] && continue
    start=$(date +%s)
    if [ $engine = cookillm ]; then
      "$build/apps/cookillm-generate" --kv q4_0 --context $((count + new_tokens)) \
        --max-new $new_tokens --prompt-file "$ids" "$COOKILLM_GGUF_PATH" \
        > "$out.ids" 2> "$out.log"
    else
      "$tools/generate_llamacpp" "$COOKILLM_GGUF_PATH" "$ids" $new_tokens $ubatch q4_0 \
        > "$out.ids" 2> "$out.log"
    fi
    "$tools/detok_llamacpp" "$COOKILLM_GGUF_PATH" < "$out.ids" > "$out.txt" 2>/dev/null
    echo "$(date -u +%T) $name $engine: $(( $(date +%s) - start )) s"
  done
done
python3 "$here/score.py" "$prompts" "$answers"
