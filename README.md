# cookiLLM

cookiLLM is an inference engine in C++20 and CUDA for one model on one GPU: Qwen4-35B-A3B in GGUF
IQ3_XXS on an RTX 3090, with contexts up to 1M tokens. It reads the same GGUF file as llama.cpp, and
its outputs stay within the spread between llama.cpp's own CPU and GPU builds.

## Supported model and hardware

| | |
|---|---|
| Model | Qwen4-35B-A3B, GGUF IQ3_XXS (two files: 15.5 GB of weights and a 41 GB n-gram table) |
| GPU | NVIDIA RTX 3090, 24 GB (sm_86) |
| Toolchain | CUDA 13.5, GCC 16, CMake 3.28 or newer, Ninja |
| OS | Linux |

Other GPUs, quantizations and models are not supported. A Metal backend is on the roadmap (#3).

## Features

- **Sparse attention over a 4-bit cache.** Qwen4's indexer scores the past in blocks and each
  query reads only the positions of the blocks it selects, plus the newest ones. Attention reads
  those cells straight out of the q4_0 cache.
- **Block selection across the whole GPU.** The top-2048 block pick runs on many SMs at once and
  matches the reference pick bit for bit, ties included. Decode runs at 106 tok/s with a full 1M-token cache.
- **q4_0 key, value and indexer cache with rotation.** Keys and values are turned by a
  Walsh-Hadamard transform before rounding, as llama.cpp does. A 1M-token context fits on the
  24 GB card, with a 23.3 GB peak.
- **Fused decode kernels and CUDA graphs.** Each decode step is recorded once and replayed at any
  position. The quantized matrix-vector kernels are llama.cpp's, bit-exact, with packed variants
  for short rows.
- **Batched prompt path.** Prompts go through in steps of up to 2048 tokens, with the step size
  chosen from free memory. Several sequences share a step.
- **n-gram table on NVMe.** The 41 GB n-gram embedding table stays memory-mapped on disk. Only the
  rows a token needs are gathered and copied to the GPU, with prefetch ahead of the step. The
  server reads the table into the page cache at startup, so decode does not wait on the disk.
- **MTP speculative decoding.** The model's multi-token prediction block drafts one token ahead,
  and the same step checks it. Greedy output is identical to plain decoding, and sampled output
  keeps the exact distribution.
- **Sampling on the head of the distribution.** Top-k, top-p and the draw order only the most
  probable tokens they need, not the whole vocabulary, so sampled decoding runs close to greedy
  speed. Ties break by token id, so a seed gives the same tokens every run.
- **OpenAI-compatible server.** `cookillm-serve` serves `/v1/chat/completions` (streamed or not),
  `/v1/models` and `/health`, with several requests in flight at once, using llama.cpp's tokenizer
  and chat template.

## Build

```bash
cmake --preset gpu
cmake --build --preset gpu
```

The `gpu` preset is a Release build with CUDA and the GPU tests. `host` builds and tests the host
code without CUDA. `release`, `debug` and `asan` (AddressSanitizer and UndefinedBehaviorSanitizer on
host code) are also available. The presets expect `nvcc` at `/opt/cuda/bin/nvcc` and GCC at
`/usr/bin/g++`.

### Tests

```bash
ctest --preset host
ctest --preset gpu
```

Tests that read the checkpoint or compare against llama.cpp need their paths. Copy
`host.env.example` to `host.env` and fill it in; a test whose entry is missing is skipped. The
kernel references come from `tools/ref` (for example `tools/ref/make_mmvq_refs.sh`), which needs a
CUDA build of llama.cpp.

## Run

`cookillm-generate` takes token ids and prints the new ids; timings go to stderr. `cookillm-text`
encodes and decodes text and renders the chat template, as JSON lines on stdin and stdout.

```bash
echo '{"encode": "The capital of France is", "add_special": false}' \
  | build/gpu/apps/cookillm-text /path/to/Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf

build/gpu/apps/cookillm-generate --kv q4_0 --max-new 256 \
  --prompt-ids 760,6511,314,9338,369 /path/to/Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf
```

| `cookillm-generate` option | |
|---|---|
| `--prompt-ids <ids>` or `--prompt-file <path>` | the prompt, as comma or whitespace separated ids |
| `--max-new <n>` | new tokens at most (default 32) |
| `--temperature <t>`, `--top-p <p>`, `--seed <s>` | sampling (default greedy) |
| `--kv f16\|q4_0` | the attention cache format (default f16) |
| `--context <n>` | tokens the cache holds (default the prompt plus `--max-new`) |
| `--step-tokens <n>` | prompt tokens per step (default the largest that fits) |
| `--mtp` | draft a token ahead with the multi-token prediction block |
| `--warm-ngram` | read the n-gram table into the page cache before the prompt |
| `--ignore-eos` | keep going past the end-of-sequence tokens |

```bash
build/gpu/apps/cookillm-serve --port 8080 --slots 2 --context 131072 \
  /path/to/Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 128}'
```

| `cookillm-serve` option | |
|---|---|
| `--host <address>`, `--port <n>` | where to listen (default 127.0.0.1:8080) |
| `--alias <name>` | the model's name in the API (default the file name) |
| `--slots <n>` | requests served at once (default 2) |
| `--context <n>` | tokens each request holds, prompt included (default 131072) |
| `--kv f16\|q4_0` | the attention cache format (default q4_0) |
| `--step-tokens <n>` | tokens per step (default the largest that fits) |
| `--mtp` | draft a token ahead with the multi-token prediction block (`--step-tokens` at least twice `--slots`) |
| `--no-warm` | skip reading the n-gram table into the page cache at startup |

`cookillm-perplexity` scores a token file in chunks and can write every position's log
probability, for comparison with llama.cpp (`tools/ref/perplexity_llamacpp.sh`).

## Numbers

### Measured

RTX 3090 24 GB, Ryzen 7 5800X, PCIe 4.0 NVMe, Linux, CUDA 13.5. All three engines load the same
GGUF file and read the same prompt token ids. Greedy decoding, 256 new tokens, end-of-sequence
ignored, unless a table says otherwise. Each table names the cookiLLM commit it was measured on.
Later commits up to main at 89e7dcc leave those code paths unchanged unless a table says so.

- cookiLLM: as named per table.
- llama.cpp: commit 7c02357. `llama-server` with `-ngl 99 -fa on`; `llama-bench` for the long
  fills and the decode after them.
- ollama: 0.40.21, which runs the model through its bundled llama-server.

**Decode, f16 cache (tok/s)**, cookiLLM at 5041480

| Prompt | cookiLLM | llama.cpp | ollama |
|---|---|---|---|
| 5 tokens | 163.5 | 129.1 | 127.4 |
| 500 tokens | 160.8 | 131.3 | 125.5 |
| 4K tokens | 151.5 | 129.8 | 121.8 |

Median of three runs.

**Decode after filling the cache, q4_0 cache (tok/s)**, cookiLLM at 17187c5

| Context filled | cookiLLM | llama.cpp |
|---|---|---|
| 262K | 132.0 | 38.9 |
| 524K | 122.9 | 22.6 |
| 1M | 106.4 | 12.3 |

128 new tokens after the fill. llama.cpp runs 1M with a 128-token batch, the largest that fits. The
cookiLLM peak is 23.8 GB at 262K, 22.4 GB at 524K and 23.3 GB at 1M.

**Prompt intake**

Two prompts sent at once, two slots, time until both finish; f16 cache.

| Prompt, each | cookiLLM | llama.cpp | ollama |
|---|---|---|---|
| 4K tokens | 1.61 s | 1.66 s | 2.34 s |
| 16K tokens | 6.58 s | 6.56 s | 8.15 s |
| 64K tokens | 28.3 s | 28.5 s | 33.7 s |

cookiLLM at 5041480 for 4K and 16K, at 6d61c4f for 64K. llama.cpp runs with
`-np 2 -b 2048 -ub 2048`, ollama with a batch of 1024 (its best of the settings tried). cookiLLM's
prompts carry 22 tokens of chat template more than the others'.

One prompt filling a q4_0 cache, time to the first new token.

| Prompt | cookiLLM | llama.cpp |
|---|---|---|
| 262K | 62.4 s (4,201 tok/s) | 68.2 s (3,842 tok/s) |
| 524K | 143.6 s (3,651 tok/s) | 167.0 s (3,139 tok/s) |
| 1M | 648.5 s (1,617 tok/s) | 990.3 s (1,059 tok/s) |

cookiLLM at a9ab327 for 262K and 524K, at 17187c5 for 1M.

**MTP.** `cookillm-generate --kv q4_0`, greedy, 256 new tokens on each of the 56 golden prompts,
cookiLLM at 6d61c4f. The output is identical to plain decoding on all 56.

| | Plain | `--mtp` | Speedup, mean per prompt | Drafts accepted, mean per prompt (pooled) | Range |
|---|---|---|---|---|---|
| 56 prompts | 159.6 tok/s | 208.0 tok/s | 1.30x | 81.9% (81.5%) | 64.5% to 99.2% |

**Server.** `cookillm-serve --kv q4_0 --mtp`, 2 slots of 128K, 512 new tokens per request,
cookiLLM at c3e9119 (the sampler change, on 6d61c4f).

| Sampling | 1 request | 2 requests at once, total |
|---|---|---|
| Greedy | 181.1 tok/s | 264.2 tok/s |
| Temperature 1.0, top-p 0.95, top-k 20 | 150.8 tok/s | 201.3 tok/s |
| Temperature 0.7, top-p 0.8, top-k 20, presence 1.5 | 151.2 tok/s | 204.9 tok/s |

### Published by others

These are other people's numbers on other files and settings: different quantizations, cache
formats, GPUs and prompts. They are not comparable to the table above line for line.

| Engine | Hardware | Model file and settings | Published | Source |
|---|---|---|---|---|
| ExLlamaV3 1.7.0 (TabbyAPI) | RTX 3090 | EXL3 2.46 bpw, Q8 cache | about 143 tok/s on a short prompt; decode 121.6 / 124.6 / 122.4 tok/s after 261K / 300K / 500K-token prompts; prefill 5,513 tok/s at 261K and 5,067 tok/s at 500K; 20.0 GB VRAM at 512K | [metal3d.org](https://www.metal3d.org/en/blog/2026/qwen4-35b-a3b-512k-context-on-rtx-3090/) |
| vLLM nightly 0.35.0rc1 | RTX 3090, PCIe 3.0 | INT4 W4A16, fp8 cache, experts offloaded to CPU, MTP 1 | decode 157 / 136 / 82 / 61 tok/s with 16K / 48K / 128K / 256K context limits; prefill 4.8K to 1.8K tok/s | [chuck9/Qwen4-35B-A3B-W4A16-1x3090](https://huggingface.co/chuck9/Qwen4-35B-A3B-W4A16-1x3090) |
| llama.cpp b12977 | RTX 3090 | Unsloth UD-Q4_K_M, all layers on the GPU | decode 126.6 tok/s at depth 0, 122.0 at 4K; prefill 4,614 tok/s (pp512) | [InsiderLLM](https://insiderllm.com/guides/qwen-4-35b-a3b-rtx-3090-3060/) |
| llama.cpp b12977 | RTX 3060 12 GB, 32 GB RAM | Unsloth UD-Q4_K_M, 24 layers of experts in RAM | decode 33.7 tok/s at depth 0, 33.3 at 4K | [InsiderLLM](https://insiderllm.com/guides/qwen-4-35b-a3b-rtx-3090-3060/) |
| Atomic Chat | RTX 4070 Laptop 8 GB, 16 GB RAM | IQ2_XS, frequently used experts kept on the GPU | 62.8 tok/s | [Atomic Chat README](https://github.com/AtomicBot-ai/Atomic-Chat/blob/main/README.md), [model card](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF) |

## Accuracy

Speed changes never move an accuracy bar. Every change passes a fixed gate before it lands:

1. **Unit and kernel tests.** Kernels are checked against a CPU reference or against llama.cpp's
   own CUDA kernels, most of them bit for bit.
2. **Goldens.** 56 prompts are scored position by position against llama.cpp on the GPU. The p50,
   p90 and p99 of the log probability gap must each stay within the spread between llama.cpp's own
   CPU and GPU builds on the same prompts, compared on a grid of 1/16 nat. The prompts are fed at
   each prompt step size the engine uses, so both the decode kernels and the prompt path are
   scored. On main (89e7dcc):

   | Prompt step | p50 | p90 | p99 |
   |---|---|---|---|
   | 8 tokens | 0.226 | 0.779 | 1.702 |
   | 256 tokens | 0.224 | 0.778 | 1.705 |
   | 1024 tokens | 0.223 | 0.778 | 1.714 |
   | 2048 tokens | 0.225 | 0.788 | 1.723 |
   | llama.cpp CPU against GPU | 0.234 | 0.786 | 1.731 |

   At a step of 2048 the p90 sits 0.002 above the spread, inside one cell of the grid.
3. **Perplexity against llama.cpp** on a long text (vLLM's Apache-2.0 source), q4_0 cache:

   | Context | cookiLLM | llama.cpp | Same top token |
   |---|---|---|---|
   | 16K | 1.5369 | 1.5357 (GPU), 1.5368 (CPU) | 98.4% |
   | 262K | 1.7075 | 1.7061 | 97.8% |
   | 524K | 1.7414 | 1.7416 | 97.6% |

   Top-token agreement is with llama.cpp's GPU build. At 16K cookiLLM agrees with it more often
   than llama.cpp's CPU build does (98.2%). The 262K and 524K gaps are inside the standard error.
   The 16K and 262K runs are from main (89e7dcc gives the same bytes as 6d61c4f); the 524K run is
   from an earlier build of the same cache path. The 16K check also runs at every prompt step from
   8 to 2048 tokens, for changes to the prompt path.
4. **Needle retrieval.** Seven passkeys per prompt at depths from 1% to 99%, three prompts at each
   of 262K, 524K and 1M tokens: 21 of 21 found at every length, the same as llama.cpp on the same
   q4_0 cache.
5. **Coding tasks against llama.cpp.** HumanEval+ (EvalPlus), all 164 problems, instruct sampling
   (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5), served by `cookillm-serve` at
   c3e9119 and by `llama-server` at 7c02357 on the same GGUF and chat template, two runs each:

   | Engine | pass@1, base | pass@1, plus |
   |---|---|---|
   | cookiLLM | 92.7, 92.7 | 89.6, 88.4 |
   | llama.cpp | 91.5, 92.7 | 89.6, 89.0 |

   The two engines agree within run-to-run noise.

MTP changes no output: with greedy decoding the tokens are identical to plain decoding, and
sampled decoding keeps the exact distribution.

## Roadmap

- **Milestone 2 (in progress):** prompt attention speed against llama.cpp's flash attention
  (#52); a faster MTP draft head with identical output; the full coding benchmark suite before
  production use (#54).
- **Milestone 3:** a prompt cache in host RAM, so the server resumes repeated prompts from saved
  checkpoints (#64).
- **Smaller GPUs:** keep the most used experts on the GPU and stream the rest, targeting an 8 GB
  VRAM budget (#61).
- **Metal:** a backend for Apple silicon (#3).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the third-party components.
