"""Measures how far two vLLM recordings of the same prompts sit from each other, on the metrics
compare.py applies to the engine, to show what agreement two valid implementations reach.

Both recordings are greedy, so up to the first position where their tokens differ, each one was
in effect teacher-forced on the other's tokens. Only those positions are scored: top-1 agreement
is then exact by construction, and the logprob metric compares each run's top 20 with the other's
log probability of the same tokens, where the other run listed them.

usage: calibrate.py <golden_dir> <other_dir>
"""

import json
import sys
from pathlib import Path

LOGPROB_NATS = 0.05


def main():
    golden_dir, other_dir = map(Path, sys.argv[1:])
    run = json.loads((golden_dir / "run.json").read_text())
    total_positions = 0
    total_within = 0
    all_deltas = []
    for prompt in run["prompts"]:
        name = prompt["name"]
        a = json.loads((golden_dir / f"{name}.json").read_text())
        b = json.loads((other_dir / f"{name}.json").read_text())
        assert a["prompt_ids"] == b["prompt_ids"], name
        shared = 0
        for x, y in zip(a["output_ids"], b["output_ids"]):
            if x != y:
                break
            shared += 1
        within = 0
        compared = 0
        deltas = []
        for position in range(shared):
            ref = {int(k): v for k, v in a["top_logprobs"][position].items()}
            other = {int(k): v for k, v in b["top_logprobs"][position].items()}
            common = ref.keys() & other.keys()
            step = [abs(other[k] - ref[k]) for k in common]
            # A token in one top 20 and not the other counts as beyond the bar.
            step_max = max(step) if len(common) == len(ref) else float("inf")
            within += step_max <= LOGPROB_NATS
            compared += 1
            deltas.extend(step)
        deltas.sort()
        total_positions += compared
        total_within += within
        all_deltas.extend(deltas)
        median = deltas[len(deltas) // 2] if deltas else float("nan")
        print(f"{name:26s} identical for {shared:3d}/{len(a['output_ids'])} tokens  "
              f"logprobs within {within}/{compared}  median delta {median:.4f}  "
              f"max {deltas[-1] if deltas else float('nan'):.4f}")
    all_deltas.sort()
    print(f"all: logprobs within {LOGPROB_NATS} nats at {total_within}/{total_positions} positions "
          f"({total_within / total_positions:.1%}); deltas median "
          f"{all_deltas[len(all_deltas) // 2]:.4f}, p99 {all_deltas[int(len(all_deltas) * 0.99)]:.4f}, "
          f"max {all_deltas[-1]:.4f}")


if __name__ == "__main__":
    main()
