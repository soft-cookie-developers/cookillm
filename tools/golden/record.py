"""Records golden generations from a running vLLM server for the engine to be compared against.

Eight fixed prompts: four short, two of about 4k tokens and two of about 16k. The long ones ask
for a summary of a vLLM source file, read from the installed package, so every prompt can be
rebuilt from this script and the venv alone. Each prompt goes to /v1/completions as token ids, so
the server sees exactly the ids recorded here, and generates greedily (temperature 0) with the top
20 log probabilities of every generated token. Prompt log probabilities stay off.

Writes one JSON file per prompt, plus run.json holding the server's flags, the package versions
and the GPU, all into <out_dir>.

usage: record.py <model_dir> <base_url> <served_name> <flags_file> <out_dir>
"""

import json
import subprocess
import sys
import time
import urllib.request
from importlib import metadata
from pathlib import Path

import vllm
from transformers import AutoTokenizer

MAX_TOKENS = 256
LOGPROBS = 20

SHORT = [
    ("raw_capital", None, "The capital of France is"),
    ("chat_linked_list", "Write a C++ function that reverses a singly linked list in place.", None),
    ("chat_threads", "Explain the difference between a process and a thread in three sentences.", None),
    ("chat_arithmetic", "What is 17 multiplied by 23? Show the steps.", None),
]

# (name, source file under the vllm package, prompt length in tokens)
LONG = [
    ("summary_4k_core", "v1/engine/core.py", 4096),
    ("summary_4k_qwen3_5", "model_executor/models/qwen3_5.py", 4096),
    ("summary_16k_scheduler", "v1/core/sched/scheduler.py", 16384),
    ("summary_16k_model_runner", "v1/worker/gpu_model_runner.py", 16384),
]

INSTRUCTION = "Summarize what the following Python module does.\n\n"


def chat_ids(tokenizer, text):
    templated = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    # The template writes the special tokens itself.
    return tokenizer.encode(templated, add_special_tokens=False)


def long_prompt_ids(tokenizer, source, target):
    """The chat prompt holding as much of the source's start as fits in target tokens."""
    overhead = len(chat_ids(tokenizer, INSTRUCTION))
    content = tokenizer.encode(source, add_special_tokens=False)
    keep = target - overhead
    # Decoding a cut and encoding it again can shift a token at the edge; shrink until it fits.
    while True:
        ids = chat_ids(tokenizer, INSTRUCTION + tokenizer.decode(content[:keep]))
        if len(ids) <= target:
            return ids
        keep -= len(ids) - target


def build_prompts(tokenizer):
    prompts = []
    for name, chat, raw in SHORT:
        ids = chat_ids(tokenizer, chat) if chat else tokenizer.encode(raw, add_special_tokens=False)
        prompts.append((name, ids))
    package = Path(vllm.__file__).parent
    for name, relative, target in LONG:
        prompts.append((name, long_prompt_ids(tokenizer, (package / relative).read_text(), target)))
    return prompts


def complete(base_url, served_name, ids):
    body = {
        "model": served_name,
        "prompt": ids,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "logprobs": LOGPROBS,
        "return_tokens_as_token_ids": True,
    }
    request = urllib.request.Request(
        base_url + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)


def token_id(key):
    """vLLM spells a token as 'token_id:N' when return_tokens_as_token_ids is set."""
    return int(key.removeprefix("token_id:"))


def golden(name, ids, reply, seconds):
    choice = reply["choices"][0]
    logprobs = choice["logprobs"]
    return {
        "name": name,
        "prompt_ids": ids,
        "output_ids": [token_id(t) for t in logprobs["tokens"]],
        "output_logprobs": logprobs["token_logprobs"],
        "top_logprobs": [{str(token_id(k)): v for k, v in step.items()} for step in logprobs["top_logprobs"]],
        "finish_reason": choice["finish_reason"],
        "text": choice["text"],
        "seconds": seconds,
    }


def gpu():
    query = "--query-gpu=name,driver_version"
    return subprocess.run(
        ["nvidia-smi", query, "--format=csv,noheader"], capture_output=True, text=True, check=True
    ).stdout.strip()


def main():
    model_dir, base_url, served_name, flags_file, out_dir = sys.argv[1:]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    run = {
        "model_dir": model_dir,
        "serve_flags": Path(flags_file).read_text().split("\n"),
        "versions": {p: metadata.version(p) for p in ("vllm", "torch", "transformers")},
        "gpu": gpu(),
        "max_tokens": MAX_TOKENS,
        "logprobs": LOGPROBS,
        "temperature": 0.0,
        "prompts": [],
    }
    for name, ids in build_prompts(tokenizer):
        start = time.monotonic()
        reply = complete(base_url, served_name, ids)
        seconds = time.monotonic() - start
        record = golden(name, ids, reply, seconds)
        (out / f"{name}.json").write_text(json.dumps(record))
        run["prompts"].append({"name": name, "prompt_tokens": len(ids), "seconds": round(seconds, 2)})
        print(f"{name}: {len(ids)} prompt tokens, {len(record['output_ids'])} out, {seconds:.1f} s", flush=True)
    (out / "run.json").write_text(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
