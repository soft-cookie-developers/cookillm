"""Reference for rotary embeddings: Qwen3_5TextRotaryEmbedding and apply_rotary_pos_emb from
transformers, configured from the checkpoint's text config (partial rotary, interleaved mrope),
computed in float32 on bf16 query and key values.

Also writes inv_freq.npy, the frequencies transformers computes. Two cases: text, where the three position axes are equal, and distinct axes as for an image
grid. Positions run up to near max_position_embeddings. Writes <case>.positions.npy ([tokens, 3]),
<case>.q.npy, <case>.k.npy and the rotated <case>.q_out.npy, <case>.k_out.npy, all float32.

usage: rope.py <model_dir> <out_dir>
"""

import sys
from pathlib import Path

# Run with -I, which leaves this script's directory off sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import (  # noqa: E402
    Qwen3_5TextRotaryEmbedding, apply_rotary_pos_emb)

from checkpoint import Checkpoint  # noqa: E402

SEED = 20261205
TOKENS = 19


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    torch.set_grad_enabled(False)
    checkpoint = Checkpoint(Path(sys.argv[1]))
    out_dir = Path(sys.argv[2])
    config = Qwen3_5TextConfig(**checkpoint.text_config())
    rotary = Qwen3_5TextRotaryEmbedding(config)
    heads, kv_heads, head_dim = (config.num_attention_heads, config.num_key_value_heads,
                                 config.head_dim)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "inv_freq.npy", rotary.inv_freq.float().numpy())

    generator = torch.Generator().manual_seed(SEED)
    limit = config.max_position_embeddings
    text = torch.cat([torch.arange(0, 8), torch.randint(0, limit, (TOKENS - 9,), generator=generator),
                      torch.tensor([limit - 1])])
    cases = {
        "text": text[:, None].expand(TOKENS, 3),
        "grid": torch.randint(0, 4096, (TOKENS, 3), generator=generator),
    }
    for case, positions in cases.items():
        q = torch.randn(TOKENS, heads, head_dim, generator=generator).to(torch.bfloat16)
        k = torch.randn(TOKENS, kv_heads, head_dim, generator=generator).to(torch.bfloat16)
        # [3, batch 1, tokens] in, float32 cos and sin [1, tokens, rotary_dim] out.
        cos, sin = rotary(q.float(), positions.t()[:, None, :].contiguous())
        # apply_rotary_pos_emb takes [batch, heads, tokens, head_dim].
        q_out, k_out = apply_rotary_pos_emb(q.float().transpose(0, 1)[None],
                                            k.float().transpose(0, 1)[None], cos, sin)
        for name, value in [("positions", positions.float()), ("q", q.float()), ("k", k.float()),
                            ("q_out", q_out[0].transpose(0, 1)),
                            ("k_out", k_out[0].transpose(0, 1))]:
            np.save(out_dir / f"{case}.{name}.npy", value.contiguous().numpy())
        print(f"{out_dir}/{case}: {TOKENS} tokens, rotary dim {cos.shape[-1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
