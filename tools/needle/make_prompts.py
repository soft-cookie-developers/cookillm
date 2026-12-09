"""Needle prompts for issue #53: passkeys hidden at several depths of a long haystack, one prompt
asking for all of them, as token ids so both engines read the same input.

Each prompt holds one needle per depth, each a sentence naming a vault and a six-digit passkey,
spliced into the haystack ids at that fraction of its length. The question at the end lists the
vaults in a shuffled order and asks for every passkey. The chat template is Qwen4's, reasoning
off, as the golden chat prompts are.

usage: make_prompts.py <haystack ids> <first .gguf> <llama-tokenize> <out dir>
                       [--lengths 262144,524288,1048576] [--sets 3]
                       [--depths 0.01,0.1,0.25,0.5,0.75,0.9,0.99] [--new-tokens 256]
"""
import argparse
import json
import random
import subprocess
from pathlib import Path

# <|im_start|>user\n ... <|im_end|>\n<|im_start|>assistant\n<think></think>
CHAT_PREFIX = [248045, 846, 198]
CHAT_SUFFIX = [248046, 198, 248045, 74455, 198, 248068, 248069]
NAMES = ["Amber", "Basalt", "Cedar", "Delta", "Ember", "Falcon", "Garnet", "Harbor", "Indigo",
         "Juniper", "Kestrel", "Lantern", "Meadow", "Nimbus", "Orchid", "Pioneer", "Quartz",
         "Raven", "Summit", "Tundra", "Umber"]


def tokenize(tool, gguf, text):
    done = subprocess.run([tool, "-m", gguf, "--ids", "--no-bos", "--log-disable", "-p", text],
                          capture_output=True, text=True, check=True)
    line = [l for l in done.stdout.splitlines() if l.startswith("[")][-1]
    return json.loads(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("haystack")
    parser.add_argument("gguf")
    parser.add_argument("tokenizer")
    parser.add_argument("out")
    parser.add_argument("--lengths", default="262144,524288,1048576")
    parser.add_argument("--sets", type=int, default=3)
    parser.add_argument("--depths", default="0.01,0.1,0.25,0.5,0.75,0.9,0.99")
    parser.add_argument("--new-tokens", type=int, default=256)
    args = parser.parse_args()
    haystack = [int(t) for t in Path(args.haystack).read_text().replace(",", " ").split()]
    depths = [float(d) for d in args.depths.split(",")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(53)
    cases = []
    for length in (int(l) for l in args.lengths.split(",")):
        for s in range(args.sets):
            names = rng.sample(NAMES, len(depths))
            needles = [{"name": n, "passkey": f"{rng.randrange(100000, 1000000)}", "depth": d}
                       for n, d in zip(names, depths)]
            pieces = [tokenize(args.tokenizer, args.gguf,
                               f"\n\nThe passkey for the {n['name']} vault is {n['passkey']}.\n\n")
                      for n in needles]
            asked = names[:]
            rng.shuffle(asked)
            question = tokenize(args.tokenizer, args.gguf,
                                "\n\nSomewhere in the text above, passkeys for several named vaults "
                                "are written. Give the passkey of each of these vaults: "
                                + ", ".join(asked) + ". Answer with one line per vault, as "
                                "\"name: passkey\", and nothing else.")
            fixed = len(CHAT_PREFIX) + len(CHAT_SUFFIX) + len(question) + sum(map(len, pieces))
            size = length - args.new_tokens - fixed
            start = (s * 373_001) % (len(haystack) - size)
            body = haystack[start:start + size]
            # Splice from the deepest needle down, so earlier offsets stay as computed.
            for n, piece in sorted(zip(needles, pieces), key=lambda x: -x[0]["depth"]):
                at = round(n["depth"] * size)
                n["at"] = len(CHAT_PREFIX) + at
                body[at:at] = piece
            ids = CHAT_PREFIX + body + question + CHAT_SUFFIX
            name = f"n{length}-s{s}"
            (out / f"{name}.ids").write_text(" ".join(map(str, ids)))
            cases.append({"name": name, "length": length, "prompt_tokens": len(ids),
                          "haystack_start": start, "asked": asked, "needles": needles})
    (out / "cases.json").write_text(json.dumps(cases, indent=1))
    print(f"{len(cases)} prompts in {out}")


if __name__ == "__main__":
    main()
