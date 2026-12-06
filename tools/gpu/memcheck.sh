#!/usr/bin/env bash
# Runs the GPU tests under compute-sanitizer memcheck. Exits nonzero on any memory error, any
# unexpected CUDA API error, or any failing test.
#
# Two passes. Tests in the CudaApiErrors suite make a CUDA API call fail on purpose and check that
# the engine reports it, so they run with API error reports off; memory access checks stay on.
# Every other test runs with API errors reported.
#
# usage: tools/gpu/memcheck.sh [build/gpu] [filter]
#   filter  a gtest filter of tests to check, '*' by default, which may hold its own negative
#           patterns. The CudaApiErrors pass runs whether or not the filter names it.
# COMPUTE_SANITIZER names the binary when it is not on PATH, for example
# /opt/cuda/bin/compute-sanitizer.
set -euo pipefail

build_dir=${1:-build/gpu}
filter=${2:-*}
tests=$build_dir/tests/cookillm_gpu_tests
expected_errors='CudaApiErrors.*'
sanitizer=${COMPUTE_SANITIZER:-compute-sanitizer}

if [[ ! -x $tests ]]; then
  echo "$tests not found; build the gpu preset first" >&2
  exit 2
fi
# An empty second pass would pass without checking anything.
if ! "$tests" --gtest_list_tests --gtest_filter="$expected_errors" | grep -q '^  '; then
  echo "no tests match $expected_errors" >&2
  exit 2
fi

# A gtest filter has one '-', after which the negative patterns are joined by ':'.
if [[ $filter == *-* ]]; then
  first_pass="$filter:$expected_errors"
else
  first_pass="$filter-$expected_errors"
fi

echo "== memcheck: $first_pass"
"$sanitizer" --tool memcheck --error-exitcode 1 \
  "$tests" --gtest_filter="$first_pass"

echo "== memcheck: $expected_errors, API error reports off"
"$sanitizer" --tool memcheck --error-exitcode 1 --report-api-errors no \
  "$tests" --gtest_filter="$expected_errors"
