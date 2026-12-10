#!/usr/bin/env bash
# The goldens at the prompt step sizes the engine runs (issue #72): compare.py with cookillm-score
# taking steps of 8 (its default, which stays on the matrix-vector kernels), 256, 1024 and 2048
# (what serve and generate take by default). Each step is judged as compare.py judges it: p50,
# p90 and p99 of |delta logprob| within the spread of the second reference build, the max
# reported. The engine's outputs are saved per step under <out dir>/s<step> and reused on a
# rerun. Nothing else should hold the GPU. Exits 1 when any step fails.
#
# usage: tools/golden/goldens_steps.sh <cookillm build dir> <golden dir> <spread dir> <out dir>
#                                      [host.env]
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
build=$1; golden=$2; spread=$3; out=$4
host_env=${5:-$here/../../host.env}
# shellcheck source=/dev/null
source "$host_env"
: "${COOKILLM_GGUF_PATH:?set in host.env}"
mkdir -p "$out"

failed=0
for step in 8 256 1024 2048; do
  python3 "$here/compare.py" --step-tokens "$step" "$build/apps/cookillm-score" \
    "$COOKILLM_GGUF_PATH" "$golden" "$spread" "$out/s$step" "$out/results-s$step.json" \
    > "$out/compare-s$step.log" 2>&1 || { tail -5 "$out/compare-s$step.log"; exit 1; }
  python3 - "$out/results-s$step.json" "$step" <<'PY' || failed=1
import json, sys
v = json.load(open(sys.argv[1]))["verdict"]
l = v["logprobs"]
cells = [f"{k} {l['engine'][k]:.4f}/{l['vllm'][k]:.4f} {'ok' if l['within'][k] else 'FAIL'}"
         for k in ("p50", "p90", "p99")]
print(f"step {sys.argv[2]:>4}: {'  '.join(cells)}  max {l['engine']['max']:.4f}/"
      f"{l['vllm']['max']:.4f} (reported)  top-1 {v['top1']['share']:.4f}  "
      f"greedy {v['greedy']['prompts']}/{v['greedy']['of']}")
sys.exit(0 if l["pass"] else 1)
PY
done
exit $failed
