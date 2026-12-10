"""Records golden generations from a running llama-server, in the same file format record.py
writes for vLLM, so compare.py and calibrate.py read either.

The prompts come from prompts.py (the eight of the "golden" set unless a set is named), built
with the model's own tokenizer and chat template through the server (/tokenize, /detokenize,
/apply-template), with reasoning effort off. Each prompt goes to /completion as token ids and
generates greedily (temperature 0) with the top 20 log probabilities of every generated token,
taken from the raw logits before sampling. The server's prompt cache is off, so every prompt is
prefilled from scratch.

The server leaves out the probabilities of a token that ends partway through a character (see
token_bytes.py). Such a position is recorded with null log probabilities: the token is there, its
reading is not, and spread.py and compare.py skip it.

Writes one JSON file per prompt, plus run.json holding the server's flags, the llama.cpp commit
and the GPU, all into <out_dir>.

usage: record_llamacpp.py <base_url> <flags_file> <llama_cpp_dir> <vllm_package_dir> <out_dir>
                          [prompt set]
"""

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import prompts
from token_bytes import TokenBytes

MAX_TOKENS = 256
LOGPROBS = 20
REASONING_EFFORT = "off"


def post(base_url, path, body, timeout=60):
    request = urllib.request.Request(
        base_url + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def get(base_url, path):
    with urllib.request.urlopen(base_url + path, timeout=60) as response:
        return json.load(response)


class ServerTokenizer:
    """prompts.py's tokenizer interface over a llama-server."""

    def __init__(self, base_url):
        self.base_url = base_url

    def encode(self, text):
        # parse_special off: text from a source file must never turn into control tokens.
        reply = post(self.base_url, "/tokenize",
                     {"content": text, "add_special": False, "parse_special": False})
        return reply["tokens"]

    def decode(self, ids):
        return post(self.base_url, "/detokenize", {"tokens": ids})["content"]

    def chat_ids(self, text):
        templated = post(self.base_url, "/apply-template", {
            "messages": [{"role": "user", "content": text}],
            # The server turns enable_thinking on by default, and Qwen4's template rejects that
            # beside reasoning effort off, so both are set.
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": REASONING_EFFORT},
        })["prompt"]
        # The template writes the special tokens itself, so they are parsed here.
        reply = post(self.base_url, "/tokenize",
                     {"content": templated, "add_special": False, "parse_special": True})
        return reply["tokens"]


def complete(base_url, ids):
    return post(base_url, "/completion", {
        "prompt": ids,
        "n_predict": MAX_TOKENS,
        "temperature": 0.0,
        "n_probs": LOGPROBS,
        "post_sampling_probs": False,
        "cache_prompt": False,
        "return_tokens": True,
    }, timeout=3600)


def readings(name, reply, token_bytes):
    """One entry of completion_probabilities per generated token, None where the server gave
    none. Fails unless the reported entries are exactly the tokens token_bytes says it reports."""
    tokens = reply["tokens"]
    steps = reply["completion_probabilities"]
    found, text = token_bytes.readings(tokens)
    kept = [token for token, read in zip(tokens, found) if read]
    if [step["id"] for step in steps] != kept:
        raise RuntimeError(f"{name}: the server's probabilities are not the tokens that end on a "
                           f"whole character ({len(steps)} entries, {len(kept)} such tokens)")
    if not text.startswith(reply["content"].encode("utf-8")):
        raise RuntimeError(f"{name}: the tokens' bytes do not spell the server's text")
    entries = iter(steps)
    return [next(entries) if read else None for read in found]


def golden(name, ids, reply, seconds, token_bytes):
    steps = readings(name, reply, token_bytes)
    return {
        "name": name,
        "prompt_ids": ids,
        "output_ids": reply["tokens"],
        "output_logprobs": [step["logprob"] if step else None for step in steps],
        "top_logprobs": [{str(t["id"]): t["logprob"] for t in step["top_logprobs"]} if step else None
                         for step in steps],
        "finish_reason": reply.get("stop_type"),
        "text": reply["content"],
        "seconds": seconds,
        "timings": reply.get("timings"),
    }


def run_command(args, cwd=None):
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def main():
    base_url, flags_file, llama_cpp_dir, vllm_package_dir, out_dir, *rest = sys.argv[1:]
    prompt_set = rest[0] if rest else "golden"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = ServerTokenizer(base_url)
    props = get(base_url, "/props")
    token_bytes = TokenBytes(llama_cpp_dir, props["model_path"])

    run = {
        "server_flags": Path(flags_file).read_text().split("\n"),
        "llama_cpp_commit": run_command(["git", "rev-parse", "HEAD"], cwd=llama_cpp_dir),
        "server_props": props,
        "gpu": run_command(["nvidia-smi", "--query-gpu=name,driver_version",
                            "--format=csv,noheader"]),
        "max_tokens": MAX_TOKENS,
        "logprobs": LOGPROBS,
        "temperature": 0.0,
        "reasoning_effort": REASONING_EFFORT,
        "prompt_set": prompt_set,
        "prompts": [],
    }
    for name, ids in prompts.build_prompts(tokenizer, vllm_package_dir, prompt_set):
        start = time.monotonic()
        reply = complete(base_url, ids)
        seconds = time.monotonic() - start
        record = golden(name, ids, reply, seconds, token_bytes)
        (out / f"{name}.json").write_text(json.dumps(record))
        run["prompts"].append({"name": name, "prompt_tokens": len(ids), "seconds": round(seconds, 2)})
        unread = record["top_logprobs"].count(None)
        print(f"{name}: {len(ids)} prompt tokens, {len(record['output_ids'])} out "
              f"({unread} without a reading), {seconds:.1f} s", flush=True)
    (out / "run.json").write_text(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
