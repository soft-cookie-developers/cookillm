"""Measures how far two vLLM recordings of the same prompts sit from each other, which is the
bar compare.py holds the engine's log probabilities to (see spread.py for the measure and the
positions it covers).

usage: calibrate.py <golden_dir> <other_dir>
"""

import json
import sys
from pathlib import Path

import spread


def describe(d):
    return (f"p50 {d['p50']:.4f}  p90 {d['p90']:.4f}  p99 {d['p99']:.4f}  max {d['max']:.4f}  "
            f"({d['count']} deltas, {d['absent']} tokens absent)")


def main():
    golden_dir, other_dir = sys.argv[1:]
    run = json.loads((Path(golden_dir) / "run.json").read_text())
    names = [p["name"] for p in run["prompts"]]
    scored = spread.scored_positions(golden_dir, other_dir, names)
    for name in names:
        steps = len(spread.load(golden_dir, name)["output_ids"])
        found = spread.vllm_spread(golden_dir, other_dir, {name: scored[name]})
        print(f"{name:26s} identical for {scored[name]:3d}/{steps} tokens  "
              f"{describe(found) if found else 'nothing to score'}")
    print(f"all {sum(scored.values())} positions: "
          f"{describe(spread.vllm_spread(golden_dir, other_dir, scored))}")


if __name__ == "__main__":
    main()
