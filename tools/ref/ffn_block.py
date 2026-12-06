"""Reference for the feed-forward half of a decoder layer, on layer 0 of the checkpoint:

  h   = post_attention_layernorm(x)                       Qwen3_5RMSNorm from transformers
  a   = silu(gate_proj(h)) * up_proj(h)                   SiluAndMul as vLLM computes it
  out = x + down_proj(a)

The projections use the int4 weights as Marlin multiplies them (bf16 scale, bf16 product) with
float32 sums. Every intermediate is rounded to bf16 where the engine stores one: h, the gate and
up outputs, a, the down output and out. x is random bf16. Writes x, h, a, down and out as float32
.npy.

usage: ffn_block.py <model_dir> <rows> <out_dir>
"""

import sys
from pathlib import Path

# Run with -I, which leaves this script's directory off sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm  # noqa: E402

from checkpoint import Checkpoint, int4_weight  # noqa: E402

LAYER = "model.language_model.layers.0"
SEED = 20261205


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (x.float() @ weight.float().t()).to(torch.bfloat16)


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    torch.set_grad_enabled(False)
    checkpoint = Checkpoint(Path(sys.argv[1]))
    rows = int(sys.argv[2])
    out_dir = Path(sys.argv[3])
    config = checkpoint.text_config()

    norm = Qwen3_5RMSNorm(config["hidden_size"], eps=config["rms_norm_eps"])
    norm.weight.data = checkpoint.tensor(LAYER + ".post_attention_layernorm.weight").clone()
    norm = norm.to(torch.bfloat16)

    generator = torch.Generator().manual_seed(SEED)
    x = torch.randn(rows, config["hidden_size"], generator=generator).to(torch.bfloat16)
    h = norm(x)
    gate = linear(h, int4_weight(checkpoint, LAYER + ".mlp.gate_proj"))
    up = linear(h, int4_weight(checkpoint, LAYER + ".mlp.up_proj"))
    a = (torch.nn.functional.silu(gate.float()) * up.float()).to(torch.bfloat16)
    down = linear(a, int4_weight(checkpoint, LAYER + ".mlp.down_proj"))
    out = (x.float() + down.float()).to(torch.bfloat16)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, value in [("x", x), ("h", h), ("a", a), ("down", down), ("out", out)]:
        np.save(out_dir / f"{LAYER}.ffn.{name}.npy", value.float().numpy())
    print(f"{out_dir}/{LAYER}.ffn.{{x,h,a,down,out}}.npy: {rows} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
