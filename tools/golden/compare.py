"""Compares the engine with the goldens record.py saved, against milestone 1's done criteria.

For each prompt, cookillm-score runs two sequences over the prompt side by side. One is fed the
golden continuation and reports its most probable tokens at each generated position (teacher
forced); the other generates greedily for as many tokens (free running). This script reads both
and checks:

  top-1        the engine's most probable token equals vLLM's on at least 99% of the positions the
               golden has a reading for
  logprobs     the engine's |delta logprob| from vLLM on vLLM's top 20 tokens is no wider than
               vLLM's own: its p50, p90 and p99 each round to no more 1/16-nat bf16 grid steps
               than those of a second vLLM recording (another attention backend) against the
               golden, both measured on the positions where the two vLLM recordings agree on
               every earlier token (see spread.py); the bar is fixed by that recorded pair. The
               max is reported beside them, with whether it is within, and not judged: it is one
               position, and llama.cpp misses it against itself across builds
  greedy       the free-running tokens equal vLLM's for the first 64 (or all of them, when vLLM
               stopped sooner) on at least 6 of the 8 prompts
  memory       weights plus one sequence's cache and workspace at 16k tokens stay under 23 GB;
               the GPU's peak memory in use during the run is reported beside it

vLLM prefills a prompt with chunked kernels while the engine feeds it one token at a time, so
exact equality is not expected anywhere.

Each prompt's engine output is saved under <engine_dir>; a prompt whose output is already there
is judged from it without running the engine again, so give each step size its own directory.

--step-tokens is passed to cookillm-score: the rows of each prompt step, half from each sequence.
Without it cookillm-score takes steps of 8, which never reach the kernels of longer prompt steps
(goldens_steps.sh runs the steps the engine uses).

usage: compare.py [--step-tokens N] <cookillm-score> <model_dir> <golden_dir> <spread_dir>
                  <engine_dir> <results.json> [prompt names...]
"""

import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import spread

TOP1_SHARE = 0.99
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


def run_engine(score, model_dir, golden, step_tokens):
    ids = golden["prompt_ids"] + golden["output_ids"]
    with tempfile.NamedTemporaryFile("w", suffix=".ids") as ids_file:
        ids_file.write(" ".join(map(str, ids)))
        ids_file.flush()
        command = [
            score,
            "--ids-file", ids_file.name,
            "--prompt-tokens", str(len(golden["prompt_ids"])),
            "--top", str(ENGINE_TOP),
            *(["--step-tokens", str(step_tokens)] if step_tokens else []),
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


def engine_output(score, model_dir, golden, engine_dir, step_tokens):
    """The engine's output for one prompt, from <engine_dir> if saved there, else from a run."""
    saved = Path(engine_dir) / f"{golden['name']}.json"
    if saved.exists():
        return json.loads(saved.read_text()) | {"reused": True}
    forced, greedy, stderr, seconds, peak_mib = run_engine(score, model_dir, golden, step_tokens)
    output = {"forced": forced, "greedy": greedy, "stderr": stderr, "seconds": round(seconds, 1),
              "peak_gpu_mib": peak_mib}
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(output))
    return output | {"reused": False}


def compare_prompt(golden, forced, greedy, scored):
    steps = len(golden["output_ids"])
    if len(forced) != steps or len(greedy) != steps:
        raise RuntimeError(f"{golden['name']}: {len(forced)} forced and {len(greedy)} greedy "
                           f"positions for {steps} golden tokens")
    top1_agree = 0
    read = 0
    for engine, reference in zip(forced, golden["top_logprobs"]):
        # A llama.cpp golden has no reading where a token ends partway through a character.
        if reference is None:
            continue
        read += 1
        reference = {int(k): v for k, v in reference.items()}
        vllm_top1 = max(reference.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        # The engine lists its tokens most probable first.
        engine_top1 = int(next(iter(engine)))
        top1_agree += engine_top1 == vllm_top1
    scored_deltas, scored_absent = spread.deltas(golden["top_logprobs"], forced, scored)
    all_deltas, all_absent = spread.deltas(golden["top_logprobs"], forced, steps)
    matched = 0
    for engine_id, vllm_id in zip(greedy, golden["output_ids"]):
        if engine_id != vllm_id:
            break
        matched += 1
    return {
        "steps": steps,
        "read": read,
        "top1_agree": top1_agree,
        "scored_positions": scored,
        "scored_deltas": scored_deltas,
        "scored_absent": scored_absent,
        "all_positions": spread.distribution(all_deltas, all_absent),
        "greedy_matched": matched,
        "greedy_needed": min(GREEDY_TOKENS, steps),
        "golden_finish": golden["finish_reason"],
    }


MEMORY_LINE = re.compile(r"memory: .* = ([0-9.]+) GiB")


def main():
    args = sys.argv[1:]
    step_tokens = None
    if args[:1] == ["--step-tokens"]:
        step_tokens = int(args[1])
        args = args[2:]
    score, model_dir, golden_dir, spread_dir, engine_dir, results_file, *only = args
    run = json.loads((Path(golden_dir) / "run.json").read_text())
    names = [p["name"] for p in run["prompts"] if not only or p["name"] in only]
    scored = spread.scored_positions(golden_dir, spread_dir, names)
    vllm = spread.vllm_spread(golden_dir, spread_dir, scored)

    results = {}
    for name in names:
        golden = spread.load(golden_dir, name)
        output = engine_output(score, model_dir, golden, engine_dir, step_tokens)
        result = compare_prompt(golden, output["forced"], output["greedy"], scored[name])
        result["prompt_tokens"] = len(golden["prompt_ids"])
        result["seconds"] = output["seconds"]
        result["peak_gpu_mib"] = output["peak_gpu_mib"]
        result["reused_engine_output"] = output["reused"]
        found = MEMORY_LINE.search(output["stderr"])
        result["one_sequence_gib"] = float(found.group(1)) if found else None
        result["engine_stderr"] = output["stderr"].strip().splitlines()
        results[name] = result
        print(f"{name:26s} {result['prompt_tokens']:6d} prompt  "
              f"top-1 {result['top1_agree']}/{result['read']}  "
              f"scored {scored[name]:3d}  "
              f"max delta {result['all_positions']['max']:.4f}  "
              f"greedy {result['greedy_matched']}/{result['greedy_needed']}  "
              f"{result['seconds']:.0f} s{' (saved)' if output['reused'] else ''}, "
              f"peak {result['peak_gpu_mib']} MiB", flush=True)

    engine = spread.distribution([d for r in results.values() for d in r.pop("scored_deltas")],
                                 sum(r["scored_absent"] for r in results.values()))

    steps = sum(r["steps"] for r in results.values())
    top1 = sum(r["top1_agree"] for r in results.values()) / sum(r["read"] for r in results.values())
    greedy_ok = sum(r["greedy_matched"] >= r["greedy_needed"] for r in results.values())
    longest = max(results.values(), key=lambda r: r["prompt_tokens"])
    memory_gb = longest["one_sequence_gib"] * 1024**3 / 1e9 if longest["one_sequence_gib"] else None
    verdict = {
        "top1": {"share": top1, "pass": top1 >= TOP1_SHARE},
        "logprobs": {"positions": sum(scored.values()), "engine": engine, "vllm": vllm,
                     "within": spread.within_spread(engine, vllm, spread.QUANTILES),
                     # Reported, not judged: the max, and the raw values without the grid.
                     "max_within": spread.within_spread(engine, vllm, ("max",))["max"],
                     "raw_no_larger": {k: engine[k] <= vllm[k] for k in (*spread.QUANTILES, "max")},
                     "pass": all(spread.within_spread(engine, vllm, spread.QUANTILES).values())},
        "greedy": {"prompts": greedy_ok, "of": len(results),
                   "pass": greedy_ok >= GREEDY_PROMPTS * len(results) / 8},
        "memory": {"gb": memory_gb, "at_prompt_tokens": longest["prompt_tokens"],
                   "peak_gpu_mib": max(r["peak_gpu_mib"] for r in results.values()),
                   "pass": memory_gb is not None and memory_gb < MEMORY_LIMIT_GB},
    }
    print(json.dumps(verdict, indent=2))
    Path(results_file).write_text(json.dumps(
        {"step_tokens": step_tokens or 8, "verdict": verdict, "prompts": results}, indent=2))


if __name__ == "__main__":
    main()
