#!/usr/bin/env bash
# Compares `cookillm-inspect <first .gguf file>` with tools/ref/list_gguf.py, which reads the files
# with llama.cpp's gguf-py. Exits 77 (skipped) unless host.env names the GGUF file, the gguf-py
# directory and a Python with numpy.
#
# usage: compare_gguf_listing.sh <cookillm-inspect> <list_gguf.py> <host.env>
set -euo pipefail

inspect_bin=$1
reference=$2
host_env=$3

if [[ -f "$host_env" ]]; then
  # shellcheck source=/dev/null
  source "$host_env"
fi
for var in COOKILLM_GGUF_PATH COOKILLM_GGUF_PY_DIR COOKILLM_REF_PYTHON; do
  if [[ -z "${!var:-}" ]]; then
    echo "$var is not set in $host_env; skipping"
    exit 77
  fi
done

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

"$inspect_bin" "$COOKILLM_GGUF_PATH" > "$work/cpp.txt"
"$COOKILLM_REF_PYTHON" -I "$reference" "$COOKILLM_GGUF_PY_DIR" "$COOKILLM_GGUF_PATH" > "$work/python.txt"

if ! cmp -s "$work/cpp.txt" "$work/python.txt"; then
  echo "listings differ:"
  diff "$work/python.txt" "$work/cpp.txt" | head -n 40
  exit 1
fi
echo "identical: $(grep -c '^tensor ' "$work/cpp.txt") tensors, $(grep -c '^kv ' "$work/cpp.txt") keys, $(tail -n 1 "$work/cpp.txt")"
