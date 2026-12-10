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
and set `COOKILLM_MODEL_DIR`. Without it those tests are skipped. The GGUF listing test also needs
`COOKILLM_GGUF_PATH` (the first file of the checkpoint), `COOKILLM_GGUF_PY_DIR` (llama.cpp's
`gguf-py`) and `COOKILLM_REF_PYTHON` (a Python with numpy).

The GPU tests of the quantized matrix-vector kernels compare against llama.cpp's own CUDA kernels.
Set `COOKILLM_LLAMA_CPP_DIR` to a CUDA build of llama.cpp and run `tools/ref/make_mmvq_refs.sh`,
which uses the GPU.

## Inspect a checkpoint

```bash
build/release/apps/cookillm-inspect /path/to/model_dir
build/release/apps/cookillm-inspect --tensors /path/to/model_dir
build/release/apps/cookillm-inspect /path/to/model-00001-of-00002.gguf
```

The first form prints the parsed model config and every tensor. `--tensors` prints only the
tensor listing and per-dtype totals, in the same format as `tools/ref/list_tensors.py`. A `.gguf`
path prints every tensor and metadata entry of every file of that checkpoint, in the same format as
`tools/ref/list_gguf.py`.
