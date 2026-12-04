#!/usr/bin/env bash
# Compares `cookillm-inspect --tensors` with tools/ref/list_tensors.py on the checkpoint named in
# host.env. Exits 77 (skipped) when no model directory is configured.
#
# usage: compare_listing.sh <cookillm-inspect> <python> <list_tensors.py> <host.env>
set -euo pipefail

inspect_bin=$1
python=$2
reference=$3
host_env=$4

if [[ -f "$host_env" ]]; then
  # shellcheck source=/dev/null
  source "$host_env"
fi
if [[ -z "${COOKILLM_MODEL_DIR:-}" ]]; then
  echo "COOKILLM_MODEL_DIR is not set in $host_env; skipping"
  exit 77
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

"$inspect_bin" --tensors "$COOKILLM_MODEL_DIR" > "$work/cpp.txt"
"$python" -I "$reference" "$COOKILLM_MODEL_DIR" > "$work/python.txt"

if ! cmp -s "$work/cpp.txt" "$work/python.txt"; then
  echo "listings differ:"
  diff "$work/python.txt" "$work/cpp.txt" | head -n 40
  exit 1
fi
echo "identical: $(grep -c '^tensor ' "$work/cpp.txt") tensors, $(tail -n 1 "$work/cpp.txt")"
