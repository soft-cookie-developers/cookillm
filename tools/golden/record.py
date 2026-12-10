"""Records golden generations from a running vLLM server for the engine to be compared against.

The eight prompts come from prompts.py, built with the model's Hugging Face tokenizer and the
installed vllm package. Each prompt goes to /v1/completions as token ids, so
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

import prompts

MAX_TOKENS = 256
LOGPROBS = 20


class HFTokenizer:
    """prompts.py's tokenizer interface over a Hugging Face tokenizer."""

    def __init__(self, model_dir):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tokenizer.decode(ids)

    def chat_ids(self, text):
        templated = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=False,
        )
        # The template writes the special tokens itself.
        return self.encode(templated)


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
    tokenizer = HFTokenizer(model_dir)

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
    for name, ids in prompts.build_prompts(tokenizer, Path(vllm.__file__).parent):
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
