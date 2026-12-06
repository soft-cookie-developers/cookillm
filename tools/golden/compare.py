"""Compares the engine with the goldens record.py saved, against milestone 1's done criteria.

For each prompt, cookillm-score runs two sequences over the prompt side by side. One is fed the
golden continuation and reports its most probable tokens at each generated position (teacher
forced); the other generates greedily for as many tokens (free running). This script reads both
and checks:

  top-1        the engine's most probable token equals vLLM's on at least 99% of positions
  logprobs     at each position, the engine's log probability of each of vLLM's top 20 tokens is
               within 0.05 nats of vLLM's; reported as the share of positions where all 20 are,
               which must also reach 99%
  greedy       the free-running tokens equal vLLM's for the first 64 (or all of them, when vLLM
               stopped sooner) on at least 6 of the 8 prompts
  memory       weights plus one sequence's cache and workspace at 16k tokens stay under 23 GB;
               the GPU's peak memory in use during the run is reported beside it

vLLM prefills a prompt with chunked kernels while the engine feeds it one token at a time, so
exact equality is not expected anywhere.

usage: compare.py <cookillm-score> <model_dir> <golden_dir> <results.json> [prompt names...]
"""

import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

TOP1_SHARE = 0.99
LOGPROB_NATS = 0.05
LOGPROB_SHARE = 0.99
GREEDY_TOKENS = 64
GREEDY_PROMPTS = 6
MEMORY_LIMIT_GB = 23.0
ENGINE_TOP = 64


class PeakMemory:
    """Samples the GPU's memory in use while a run goes on."""

    def __init__(self):
        self.peak_mib = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self._stop.is_set():
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
            ).stdout
            if out.strip():
                self.peak_mib = max(self.peak_mib, int(out.split()[0]))
            self._stop.wait(0.5)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()


def run_engine(score, model_dir, golden):
    ids = golden["prompt_ids"] + golden["output_ids"]
    with tempfile.NamedTemporaryFile("w", suffix=".ids") as ids_file:
        ids_file.write(" ".join(map(str, ids)))
        ids_file.flush()
        command = [
            score,
            "--ids-file", ids_file.name,
            "--prompt-tokens", str(len(golden["prompt_ids"])),
            "--top", str(ENGINE_TOP),
            model_dir,
        ]
        start = time.monotonic()
        with PeakMemory() as memory:
            done = subprocess.run(command, capture_output=True, text=True)
        seconds = time.monotonic() - start
    if done.returncode != 0:
        raise RuntimeError(f"{golden['name']}: cookillm-score failed:\n{done.stderr}")
    forced = []
    greedy = []
    for line in done.stdout.splitlines():
        fields = line.split()
        if fields[0] == "T":
            forced.append({int(i): float(lp) for i, lp in (f.split(":") for f in fields[2:])})
        elif fields[0] == "G":
            greedy = [int(f) for f in fields[1:]]
    return forced, greedy, done.stderr, seconds, memory.peak_mib


def compare_prompt(golden, forced, greedy):
    steps = len(golden["output_ids"])
    if len(forced) != steps or len(greedy) != steps:
        raise RuntimeError(f"{golden['name']}: {len(forced)} forced and {len(greedy)} greedy "
                           f"positions for {steps} golden tokens")
    top1_agree = 0
    within = 0
    deltas = []
    missing = 0
    worst = None
    for position, (engine, reference) in enumerate(zip(forced, golden["top_logprobs"])):
        reference = {int(k): v for k, v in reference.items()}
        vllm_top1 = max(reference.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        engine_top1 = next(iter(engine))
        top1_agree += engine_top1 == vllm_top1
        step_max = 0.0
        for token, logprob in reference.items():
            if token not in engine:
                # Beyond the engine's top 64: as far off as anything can be at this position.
                missing += 1
                step_max = float("inf")
                continue
            delta = abs(engine[token] - logprob)
            deltas.append(delta)
            step_max = max(step_max, delta)
        within += step_max <= LOGPROB_NATS
        if worst is None or step_max > worst["max_delta"]:
            worst = {"position": position, "max_delta": step_max}
    matched = 0
    for engine_id, vllm_id in zip(greedy, golden["output_ids"]):
        if engine_id != vllm_id:
            break
        matched += 1
    deltas.sort()
    return {
        "steps": steps,
        "top1_agree": top1_agree,
        "logprob_within": within,
        "logprob_missing": missing,
        "delta_median": deltas[len(deltas) // 2] if deltas else None,
        "delta_p99": deltas[int(len(deltas) * 0.99)] if deltas else None,
        "delta_max": deltas[-1] if deltas else None,
        "worst_position": worst,
        "greedy_matched": matched,
        "greedy_needed": min(GREEDY_TOKENS, steps),
        "golden_finish": golden["finish_reason"],
    }


MEMORY_LINE = re.compile(r"memory: .* = ([0-9.]+) GiB")


def main():
    score, model_dir, golden_dir, results_file, *only = sys.argv[1:]
    run = json.loads((Path(golden_dir) / "run.json").read_text())
    names = [p["name"] for p in run["prompts"] if not only or p["name"] in only]

    results = {}
    for name in names:
        golden = json.loads((Path(golden_dir) / f"{name}.json").read_text())
        forced, greedy, stderr, seconds, peak_mib = run_engine(score, model_dir, golden)
        result = compare_prompt(golden, forced, greedy)
        result["prompt_tokens"] = len(golden["prompt_ids"])
        result["seconds"] = round(seconds, 1)
        result["peak_gpu_mib"] = peak_mib
        found = MEMORY_LINE.search(stderr)
        result["one_sequence_gib"] = float(found.group(1)) if found else None
        result["engine_stderr"] = stderr.strip().splitlines()
        results[name] = result
        print(f"{name:26s} {result['prompt_tokens']:6d} prompt  "
              f"top-1 {result['top1_agree']}/{result['steps']}  "
              f"logprobs within {result['logprob_within']}/{result['steps']}  "
              f"max delta {result['delta_max']:.4f}  "
              f"greedy {result['greedy_matched']}/{result['greedy_needed']}  "
              f"{seconds:.0f} s, peak {peak_mib} MiB", flush=True)

    steps = sum(r["steps"] for r in results.values())
    top1 = sum(r["top1_agree"] for r in results.values()) / steps
    within = sum(r["logprob_within"] for r in results.values()) / steps
    greedy_ok = sum(r["greedy_matched"] >= r["greedy_needed"] for r in results.values())
    longest = max(results.values(), key=lambda r: r["prompt_tokens"])
    memory_gb = longest["one_sequence_gib"] * 1024**3 / 1e9 if longest["one_sequence_gib"] else None
    verdict = {
        "top1": {"share": top1, "pass": top1 >= TOP1_SHARE},
        "logprobs": {"share": within, "pass": within >= LOGPROB_SHARE},
        "greedy": {"prompts": greedy_ok, "of": len(results),
                   "pass": greedy_ok >= GREEDY_PROMPTS * len(results) / 8},
        "memory": {"gb": memory_gb, "at_prompt_tokens": longest["prompt_tokens"],
                   "peak_gpu_mib": max(r["peak_gpu_mib"] for r in results.values()),
                   "pass": memory_gb is not None and memory_gb < MEMORY_LIMIT_GB},
    }
    print(json.dumps(verdict, indent=2))
    Path(results_file).write_text(json.dumps({"verdict": verdict, "prompts": results}, indent=2))


if __name__ == "__main__":
    main()
