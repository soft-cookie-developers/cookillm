"""The eight golden prompts, built the same way for any model from its own tokenizer.

Four short prompts, two of about 4k tokens and two of about 16k. The long ones ask for a summary
of a vLLM source file, read from an installed vllm package, so every prompt can be rebuilt from a
tokenizer and that package alone.

A tokenizer here is anything with three methods:
  encode(text) -> ids, with no special tokens added
  decode(ids) -> text
  chat_ids(text) -> ids of a one-turn user chat with the generation prompt, reasoning off
"""

from pathlib import Path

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


def long_prompt_ids(tokenizer, source, target):
    """The chat prompt holding as much of the source's start as fits in target tokens."""
    overhead = len(tokenizer.chat_ids(INSTRUCTION))
    content = tokenizer.encode(source)
    keep = target - overhead
    # Decoding a cut and encoding it again can shift a token at the edge; shrink until it fits.
    while True:
        ids = tokenizer.chat_ids(INSTRUCTION + tokenizer.decode(content[:keep]))
        if len(ids) <= target:
            return ids
        keep -= len(ids) - target


def build_prompts(tokenizer, vllm_package_dir):
    """[(name, prompt ids)] for the eight prompts, in order."""
    prompts = []
    for name, chat, raw in SHORT:
        ids = tokenizer.chat_ids(chat) if chat else tokenizer.encode(raw)
        prompts.append((name, ids))
    package = Path(vllm_package_dir)
    for name, relative, target in LONG:
        prompts.append((name, long_prompt_ids(tokenizer, (package / relative).read_text(), target)))
    return prompts
