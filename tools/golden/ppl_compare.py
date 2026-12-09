"""Compares per-position perplexity records (issue #22).

Each file is what cookillm-perplexity --out or tools/ref/perplexity_llamacpp.cpp writes: per
scored position, a float32 log probability of the next token and an int32 most probable token.
Prints each file's perplexity, then for each against the first: top-1 agreement (the share of
positions with the same most probable token) and the mean and p99 of |logprob difference|.

usage: ppl_compare.py <reference records> <records> [<records> ...]
"""
import math
import struct
import sys


def read(path):
    data = open(path, "rb").read()
    return [struct.unpack_from("<fi", data, i) for i in range(0, len(data), 8)]


def perplexity(records):
    return math.exp(-sum(lp for lp, _ in records) / len(records))


def main():
    paths = sys.argv[1:]
    if len(paths) < 2:
        sys.exit(__doc__)
    ref = read(paths[0])
    print(f"{paths[0]}: perplexity {perplexity(ref):.4f} over {len(ref)} positions")
    for path in paths[1:]:
        other = read(path)
        if len(other) != len(ref):
            sys.exit(f"{path} holds {len(other)} positions, the reference {len(ref)}")
        agree = sum(a[1] == b[1] for a, b in zip(ref, other)) / len(ref)
        deltas = sorted(abs(a[0] - b[0]) for a, b in zip(ref, other))
        print(f"{path}: perplexity {perplexity(other):.4f}, top-1 agreement {agree:.4f}, "
              f"|dlogprob| mean {sum(deltas) / len(deltas):.4f} p99 "
              f"{deltas[int(0.99 * (len(deltas) - 1))]:.4f}")


if __name__ == "__main__":
    main()
