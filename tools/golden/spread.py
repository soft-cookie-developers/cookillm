"""How far one set of log probabilities sits from a golden recording's, measured the same way for
the engine and for a second vLLM recording, so the engine can be held to vLLM's own spread.

The measure: at each scored position, for each of the golden's top 20 tokens, the absolute
difference between the golden's log probability and the other side's for the same token. A second
vLLM recording lists only its own top 20, so a golden token near the cutoff is sometimes absent
from it; such tokens are counted apart rather than measured. The engine lists its top 64, which
has held every golden top-20 token so far, and its count of absent tokens is reported the same way.

The positions: two greedy vLLM recordings are in effect teacher-forced on each other's tokens only
up to the first position where they differ, so the spread is measured on that shared prefix of
each prompt, and the engine is scored on the same positions. A llama.cpp recording has no reading
at a token that ends partway through a character (record_llamacpp.py); a position where either
side has none is left out of the measure.
"""

import json
import math
from pathlib import Path

QUANTILES = {"p50": 0.50, "p90": 0.90, "p99": 0.99}
# vLLM's log probabilities come from bf16 logits, which at these magnitudes are spaced 1/16 nat
# apart; the bar compares percentiles in whole steps of this grid.
GRID_NATS = 1 / 16


def load(directory, name):
    return json.loads((Path(directory) / f"{name}.json").read_text())


def shared_prefix(a_ids, b_ids):
    """The number of leading tokens two recordings agree on."""
    length = 0
    for a, b in zip(a_ids, b_ids):
        if a != b:
            break
        length += 1
    return length


def deltas(golden_tops, other_tops, positions):
    """|golden - other| over the golden's top tokens at the first `positions` positions, and the
    number of those tokens the other side did not list.

    Both arguments hold one {token id: log probability} dict per position, or None where a
    recording has no reading; keys may be strings, as JSON stores them.
    """
    found = []
    absent = 0
    for position in range(positions):
        if golden_tops[position] is None or other_tops[position] is None:
            continue
        other = {int(k): v for k, v in other_tops[position].items()}
        for token, logprob in golden_tops[position].items():
            other_logprob = other.get(int(token))
            if other_logprob is None:
                absent += 1
            else:
                found.append(abs(other_logprob - logprob))
    return found, absent


def distribution(values, absent):
    """Nearest-rank p50, p90 and p99, the maximum, the count of a list of deltas, and the count
    of tokens left out of it."""
    values = sorted(values)
    count = len(values)
    if count == 0:
        return None
    result = {key: values[math.ceil(q * count) - 1] for key, q in QUANTILES.items()}
    result["max"] = values[-1]
    result["count"] = count
    result["absent"] = absent
    return result


def scored_positions(golden_dir, spread_dir, names):
    """For each prompt, the positions where the two vLLM recordings saw the same tokens."""
    return {
        name: shared_prefix(load(golden_dir, name)["output_ids"],
                            load(spread_dir, name)["output_ids"])
        for name in names
    }


def vllm_spread(golden_dir, spread_dir, positions):
    """The second vLLM recording's deltas from the golden on the scored positions."""
    values = []
    absent = 0
    for name, count in positions.items():
        golden = load(golden_dir, name)
        other = load(spread_dir, name)
        if golden["prompt_ids"] != other["prompt_ids"]:
            raise ValueError(f"{name}: the two recordings have different prompts")
        found, missing = deltas(golden["top_logprobs"], other["top_logprobs"], count)
        values += found
        absent += missing
    return distribution(values, absent)


def grid_steps(delta):
    """The nearest whole number of grid steps a delta spans."""
    return round(delta / GRID_NATS)


def within_spread(engine, vllm, keys=(*QUANTILES, "max")):
    """At each of `keys`, whether the engine stays within vLLM's own spread: it is outside only if
    it lands a whole grid step past it, that is, if its value rounds to more 1/16-nat steps than
    vLLM's. The bar judges QUANTILES; the max is a single position, which a second vLLM backend
    misses on its own, so it is reported and not judged.

    vLLM's logits are bf16, so its log probabilities, and every delta from them, sit on the grid
    plus an offset of about 1e-4 nats from the log-sum-exp. Comparing raw values would decide a
    percentile that lands on the same step on both sides by that offset alone.
    """
    return {key: grid_steps(engine[key]) <= grid_steps(vllm[key]) for key in keys}
