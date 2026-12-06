# cookiLLM

An inference engine in C++20 and CUDA for Qwen3.8-27B (4-bit AutoRound weights) on one RTX 3090.

## Build

Requirements: CMake 3.28 or newer, Ninja, CUDA 13.5 at `/opt/cuda`, GCC 16 at `/usr/bin/g++`.

```bash
cmake --preset release
cmake --build --preset release
ctest --preset release
```

Presets: `release`, `debug`, `asan` (AddressSanitizer and UndefinedBehaviorSanitizer on host code, built at -O1).

Tests that read the real checkpoint need its location. Copy `host.env.example` to `host.env`
and set `COOKILLM_MODEL_DIR`. Without it those tests are skipped.

## Inspect a checkpoint

```bash
build/release/apps/cookillm-inspect /path/to/model_dir
build/release/apps/cookillm-inspect --tensors /path/to/model_dir
```

The first form prints the parsed model config and every tensor. `--tensors` prints only the
tensor listing and per-dtype totals, in the same format as `tools/ref/list_tensors.py`.
