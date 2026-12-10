"""The needle grid of issue #53 from the answers run.sh saved: for each engine, the passkeys found
by length and depth, and every needle one engine found and the other missed.

A needle counts as found when its passkey appears on the answer line that names its vault. A case
an engine could not run (run.sh leaves its answer empty) is listed as failed and kept out of that
engine's grid.

usage: score.py <prompt dir> <answers dir>
"""
import json
import sys
from pathlib import Path

ENGINES = ("cookillm", "llamacpp")


def found(text, needle):
    for line in text.splitlines():
        if needle["name"].lower() in line.lower():
            return needle["passkey"] in line
    return False


def main():
    prompts, answers = Path(sys.argv[1]), Path(sys.argv[2])
    cases = json.loads((prompts / "cases.json").read_text())
    depths = sorted({n["depth"] for c in cases for n in c["needles"]})
    lengths = sorted({c["length"] for c in cases})
    grid = {e: {} for e in ENGINES}
    only = []
    failed = []
    for case in cases:
        texts = {}
        for e in ENGINES:
            path = answers / f"{case['name']}.{e}.txt"
            texts[e] = path.read_text() if path.exists() else None
            if texts[e] == "":
                failed.append((case["name"], e))
                texts[e] = None
        for n in case["needles"]:
            hits = {e: texts[e] is not None and found(texts[e], n) for e in ENGINES}
            for e in ENGINES:
                if texts[e] is not None:
                    cell = grid[e].setdefault((case["length"], n["depth"]), [0, 0])
                    cell[0] += hits[e]
                    cell[1] += 1
            if all(texts[e] is not None for e in ENGINES) and hits["cookillm"] != hits["llamacpp"]:
                only.append((case["name"], n["name"], n["depth"],
                             "llama.cpp only" if hits["llamacpp"] else "cookiLLM only"))
    for e in ENGINES:
        print(f"{e}: passkeys found, length by depth")
        print("  length   " + " ".join(f"{d:>6}" for d in depths))
        for length in lengths:
            cells = [grid[e].get((length, d)) for d in depths]
            print(f"  {length:>8} " + " ".join(f"{c[0]}/{c[1]:<4}" if c else "  -   " for c in cells))
    for name, e in failed:
        print(f"{e} could not run {name} (see {name}.{e}.log)")
    print("found by one engine only:" if only else "no needle found by one engine only")
    for row in only:
        print("  %s %s depth %s: %s" % row)


if __name__ == "__main__":
    main()
