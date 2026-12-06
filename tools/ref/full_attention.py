"""Reference for a full attention layer decoding a sequence token by token, on layer 3 of the
checkpoint. Causal attention over all tokens at once gives each token exactly what a decode step
sees: itself and every earlier token in the cache.

  q, gate  = split per head of q_proj(x)          [tokens, heads, 2 * head_dim]
  k, v     = k_proj(x), v_proj(x)
  q, k     = q_norm(q), k_norm(k)                 Qwen3_5RMSNorm from transformers
  q, k     = rope(q), rope(k)                     transformers' rotary tables, float32 math
  attn     = softmax(q k^T / sqrt(head_dim)) v    causal, GQA, float32
  gated    = attn * sigmoid(gate)                 as the model code, in bf16
  out      = o_proj(gated)

The projections use the int4 weights as Marlin multiplies them, with float32 sums. Every
intermediate is rounded to bf16 where the engine stores one. x is random bf16 and positions are
0, 1, ... on all three axes, as for text. Writes x, q_raw and k_raw (the projections before their
norms), q and k (after RoPE), gate, v, attn, gated and out as float32 .npy.

usage: full_attention.py <model_dir> <layer> <tokens> <out_dir>
"""

import sys
from pathlib import Path

# Run with -I, which leaves this script's directory off sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import (  # noqa: E402
    Qwen3_5RMSNorm, Qwen3_5TextRotaryEmbedding, rotate_half)

from checkpoint import Checkpoint, int4_weight  # noqa: E402

SEED = 20261206
BF16 = torch.bfloat16


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (x.float() @ weight.float().t()).to(BF16)


def norm(checkpoint: Checkpoint, name: str, dim: int, eps: float) -> Qwen3_5RMSNorm:
    module = Qwen3_5RMSNorm(dim, eps=eps)
    module.weight.data = checkpoint.tensor(name).clone()
    return module.to(BF16)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [tokens, heads, head_dim] bf16; cos, sin [tokens, rotary_dim] float32."""
    rotary = cos.shape[-1]
    x = x.float()
    x_rot, x_pass = x[..., :rotary], x[..., rotary:]
    x_rot = x_rot * cos[:, None, :] + rotate_half(x_rot) * sin[:, None, :]
    return torch.cat([x_rot, x_pass], dim=-1).to(BF16)


def main() -> int:
    if len(sys.argv) != 5:
        print(__doc__, file=sys.stderr)
        return 2
    torch.set_grad_enabled(False)
    checkpoint = Checkpoint(Path(sys.argv[1]))
    layer = sys.argv[2]
    tokens = int(sys.argv[3])
    out_dir = Path(sys.argv[4])
    config = Qwen3_5TextConfig(**checkpoint.text_config())
    heads, kv_heads, head_dim = (config.num_attention_heads, config.num_key_value_heads,
                                 config.head_dim)
    eps = config.rms_norm_eps

    generator = torch.Generator().manual_seed(SEED)
    x = torch.randn(tokens, config.hidden_size, generator=generator).to(BF16)

    q_gate = linear(x, int4_weight(checkpoint, layer + ".q_proj")).view(tokens, heads,
                                                                         2 * head_dim)
    q_raw, gate = q_gate[..., :head_dim], q_gate[..., head_dim:]
    k_raw = linear(x, int4_weight(checkpoint, layer + ".k_proj")).view(tokens, kv_heads, head_dim)
    v = linear(x, int4_weight(checkpoint, layer + ".v_proj")).view(tokens, kv_heads, head_dim)
    q = norm(checkpoint, layer + ".q_norm.weight", head_dim, eps)(q_raw)
    k = norm(checkpoint, layer + ".k_norm.weight", head_dim, eps)(k_raw)

    positions = torch.arange(tokens)[None, None, :].expand(3, 1, tokens)
    cos, sin = Qwen3_5TextRotaryEmbedding(config)(x.float(), positions)
    q = rope(q, cos[0], sin[0])
    k = rope(k, cos[0], sin[0])

    # [heads, tokens, tokens] scores, each query head reading its group's key and value head.
    group = heads // kv_heads
    k_heads = k.float().repeat_interleave(group, dim=1).transpose(0, 1)
    v_heads = v.float().repeat_interleave(group, dim=1).transpose(0, 1)
    scores = q.float().transpose(0, 1) @ k_heads.transpose(1, 2) * head_dim**-0.5
    causal = torch.ones(tokens, tokens, dtype=torch.bool).tril()
    scores = scores.masked_fill(~causal, float("-inf"))
    attn = (torch.softmax(scores, dim=-1) @ v_heads).transpose(0, 1).to(BF16)

    gated = (attn * torch.sigmoid(gate)).reshape(tokens, heads * head_dim)
    assert gated.dtype == BF16
    out = linear(gated, int4_weight(checkpoint, layer + ".o_proj"))

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = [("x", x), ("q_raw", q_raw), ("k_raw", k_raw), ("q", q), ("k", k), ("gate", gate),
             ("v", v), ("attn", attn), ("gated", gated), ("out", out)]
    for name, value in saved:
        np.save(out_dir / f"{layer}.{name}.npy", value.float().contiguous().numpy())
    print(f"{out_dir}/{layer}.{{{','.join(name for name, _ in saved)}}}.npy: {tokens} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
