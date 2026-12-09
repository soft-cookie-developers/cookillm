"""Compares per-position perplexity records (issue #22).

Each file is what cookillm-perplexity --out or tools/ref/perplexity_llamacpp.cpp writes: per
scored position, a float32 log probability of the next token and an int32 most probable token.
Prints each file's perplexity, then for each against the first: top-1 agreement (the share of
positions with the same most probable token) and the mean and p99 of |logprob difference|.

With --spread, the records of a second build of the reference (llama.cpp on the CPU against
llama.cpp on the GPU) set the bar: each other file passes when its top-1 agreement is at least
the spread's and its mean and p99 |logprob difference| are at most the spread's. Exits 1 when
any file fails.

usage: ppl_compare.py [--spread <records>] <reference records> <records> [<records> ...]
"""
import math
import struct
import sys


def read(path):
    data = open(path, "rb").read()
    return [struct.unpack_from("<fi", data, i) for i in range(0, len(data), 8)]


def perplexity(records):
    return math.exp(-sum(lp for lp, _ in records) / len(records))


def against(ref, path):
    """Top-1 agreement, mean and p99 |logprob difference| of the records at `path` against ref."""
    other = read(path)
    if len(other) != len(ref):
        sys.exit(f"{path} holds {len(other)} positions, the reference {len(ref)}")
    agree = sum(a[1] == b[1] for a, b in zip(ref, other)) / len(ref)
    deltas = sorted(abs(a[0] - b[0]) for a, b in zip(ref, other))
    mean = sum(deltas) / len(deltas)
    p99 = deltas[int(0.99 * (len(deltas) - 1))]
    print(f"{path}: perplexity {perplexity(other):.4f}, top-1 agreement {agree:.4f}, "
          f"|dlogprob| mean {mean:.4f} p99 {p99:.4f}", end="")
    return agree, mean, p99


def main():
    args = sys.argv[1:]
    spread_path = None
    if args[:1] == ["--spread"]:
        if len(args) < 2:
            sys.exit(__doc__)
        spread_path, args = args[1], args[2:]
    if len(args) < 2:
        sys.exit(__doc__)
    ref = read(args[0])
    print(f"{args[0]}: perplexity {perplexity(ref):.4f} over {len(ref)} positions")
    bar = None
    if spread_path is not None:
        bar = against(ref, spread_path)
        print("  (the bar)")
    failed = False
    for path in args[1:]:
        agree, mean, p99 = against(ref, path)
        if bar is None:
            print()
            continue
        ok = agree >= bar[0] and mean <= bar[1] and p99 <= bar[2]
        failed |= not ok
        print("  pass" if ok else "  FAIL")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
