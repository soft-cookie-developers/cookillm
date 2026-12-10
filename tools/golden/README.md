# Accuracy gate

A speed change is reported as a win only after it passes the checks below, reported beside its
speed numbers. No tolerance is loosened to make a change pass.

## Goldens (every change)

`compare.py` runs `cookillm-score` over the recorded prompts and judges the engine's
|delta logprob| against the reference's top tokens. p50, p90 and p99 must each be within the
spread of a second build of the reference (llama.cpp on the CPU against llama.cpp on the GPU), on
a grid of 1/16 nat. The max is reported beside them and not judged: it is one position, and
llama.cpp misses it against itself across builds.

Run it at the default step, and also at the steps the change touches.

## Perplexity per prompt step (every change to the prompt path)

Decided in issue #56. The goldens' p99 comes from 56 prompts, and a few of them dominate its 1%
tail. Paths that differ only in rounding move it by up to about 0.15, so it cannot see a small
change on the prompt path. This check scores 32,764 positions per step:

```bash
tools/golden/ppl_steps.sh refs/ppl-text/ids.txt build/gpu <records dir>
```

It runs `cookillm-perplexity` at 16K tokens, over 4 chunks, with the q4_0 cache, in prompt steps
of 8, 64, 256, 1024 and 2048. Each step is scored against llama.cpp on the GPU over the same
positions. A step passes when its top-1 agreement is at least, and its mean and p99
|delta logprob| at most, those of llama.cpp on the CPU against the same GPU run (`ppl_compare.py --spread`). It takes
about 8 minutes a step. The llama.cpp records are made once and reused.

## Long contexts (each change to the fill)

- Perplexity at 262K against llama.cpp on the same q4_0 cache (#22):
  `cookillm-perplexity --context 262144 --chunks 1 --kv q4_0`, then `ppl_compare.py`.
- Needles at 262K, 524K and 1M against llama.cpp (#53): `tools/needle/run.sh`. cookiLLM must
  find every passkey llama.cpp finds.
