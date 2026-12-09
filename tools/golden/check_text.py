"""Checks the engine's tokenizer and chat template against llama.cpp's, prompt by prompt.

usage: check_text.py <cookillm-text> <model.gguf> <vllm_package_dir> <records dir>

Rebuilds the golden prompts (prompts.py) through cookillm-text, the same way record_llamacpp.py
built them through llama-server's /tokenize and /apply-template, and compares each prompt's ids
with the prompt_ids a llama.cpp record holds. Exits 1 when any prompt differs.
"""

import json
import subprocess
import sys
from pathlib import Path

import prompts
from record_llamacpp import REASONING_EFFORT


class EngineTokenizer:
    """prompts.py's tokenizer interface over cookillm-text's JSON lines."""

    def __init__(self, binary, model):
        self.process = subprocess.Popen([binary, model], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True)

    def ask(self, request):
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        reply = json.loads(self.process.stdout.readline())
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def encode(self, text):
        return self.ask({"encode": text, "add_special": False, "parse_special": False})["ids"]

    def decode(self, ids):
        return self.ask({"decode": ids, "render_special": True})["text"]

    def chat_ids(self, text):
        return self.ask({
            "chat": [{"role": "user", "content": text}],
            "variables": {"enable_thinking": False, "reasoning_effort": REASONING_EFFORT},
        })["ids"]

    def close(self):
        self.process.stdin.close()
        self.process.wait()


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    binary, model, vllm_package_dir, records = sys.argv[1:]
    run = json.loads((Path(records) / "run.json").read_text())
    tokenizer = EngineTokenizer(binary, model)
    failed = 0
    try:
        built = prompts.build_prompts(tokenizer, vllm_package_dir, run.get("prompt_set", "golden"))
    finally:
        tokenizer.close()
    for name, ids in built:
        expected = json.loads((Path(records) / f"{name}.json").read_text())["prompt_ids"]
        if ids == expected:
            print(f"{name}: {len(ids)} ids, same")
            continue
        failed += 1
        at = first_difference(ids, expected)
        print(f"{name}: differs at {at} of {len(ids)} (llama.cpp {len(expected)}): "
              f"{ids[at:at + 5]} vs {expected[at:at + 5]}")
    print(f"{len(built) - failed} of {len(built)} prompts match")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
