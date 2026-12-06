"""Reference for a Gated DeltaNet layer decoding a sequence token by token, on layer 0 of the
checkpoint, with the rounding points of vLLM, which serves the model: each fused stage computes in
float32 and rounds once. transformers is used for the config and the checkpoint only; its torch
fallbacks round the conv, the q/k L2 norm and the gated norm in bf16 more often than vLLM does.

  qkv, z   = in_proj_qkv(x), in_proj_z(x)            int4, float32 sums, bf16
  b, a     = in_proj_b(x), in_proj_a(x)              bf16 weights, float32 sums, bf16
  conv     = bf16(silu(sum_j w[c, j] x[t - 3 + j]))  causal_conv1d_update: float32, zero history
  q, k, v  = split(conv)                             [16 x 128], [16 x 128], [48 x 128]
  q, k     = q / sqrt(|q|^2 + 1e-6), likewise k      float32; q is then scaled by 128^-0.5
  g        = -exp(A_log) * softplus(a + dt_bias)     float32, softplus threshold 20
  beta     = bf16(sigmoid(b))
  S        = S * exp(g); u = (v - S k) * beta; S += u k^T; core = bf16(S q)
                                                     the recurrence, float32 state [48, 128 v, 128 k]
  normed   = bf16(core / rms(core) * w * silu(z))    vLLM's RMSNormGated, float32, per head
  out      = out_proj(normed)                        int4

Value head h reads key head h // 3. x is random bf16. Writes x, qkv, z, a, b, conv, g, beta,
core, normed and out as float32 .npy, [tokens, ...], and state, the recurrent state after the last
token, [48, 128, 128].

usage: gated_deltanet.py <model_dir> <layer> <tokens> <out_dir>
"""

import sys
from pathlib import Path

# Run with -I, which leaves this script's directory off sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig  # noqa: E402

from checkpoint import Checkpoint, int4_weight  # noqa: E402

SEED = 20261207
BF16 = torch.bfloat16
SOFTPLUS_THRESHOLD = 20.0


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (x.float() @ weight.float().t()).to(BF16)


def causal_conv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """x [tokens, channels] bf16, weight [channels, width]; each output sums the newest `width`
    inputs, oldest first, from a history of zeros, then applies silu: all float32, one rounding."""
    width = weight.shape[1]
    w = weight.float()
    padded = torch.cat([torch.zeros(width - 1, x.shape[1]), x.float()])
    acc = torch.zeros(x.shape, dtype=torch.float32)
    for j in range(width):
        acc = acc + w[:, j] * padded[j:j + x.shape[0]]
    return (acc / (1 + torch.exp(-acc))).to(BF16)


def l2norm(x: torch.Tensor) -> torch.Tensor:
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def rms_norm_gated(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor,
                   eps: float) -> torch.Tensor:
    x = x.float()
    rstd = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    z = gate.float()
    return (x * rstd * weight.float() * (z * torch.sigmoid(z))).to(BF16)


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
    key_heads, value_heads = config.linear_num_key_heads, config.linear_num_value_heads
    key_dim, value_dim = config.linear_key_head_dim, config.linear_value_head_dim
    eps = config.rms_norm_eps

    generator = torch.Generator().manual_seed(SEED)
    x = torch.randn(tokens, config.hidden_size, generator=generator).to(BF16)

    qkv = linear(x, int4_weight(checkpoint, layer + ".in_proj_qkv"))
    z = linear(x, int4_weight(checkpoint, layer + ".in_proj_z"))
    b = linear(x, checkpoint.tensor(layer + ".in_proj_b.weight"))
    a = linear(x, checkpoint.tensor(layer + ".in_proj_a.weight"))

    conv = causal_conv(qkv, checkpoint.tensor(layer + ".conv1d.weight").squeeze(1))
    q, k, v = torch.split(conv.float(), [key_heads * key_dim, key_heads * key_dim,
                                         value_heads * value_dim], dim=-1)
    q = l2norm(q.reshape(tokens, key_heads, key_dim)) * key_dim**-0.5
    k = l2norm(k.reshape(tokens, key_heads, key_dim))
    v = v.reshape(tokens, value_heads, value_dim)

    a_log = checkpoint.tensor(layer + ".A_log").float()
    dt_bias = checkpoint.tensor(layer + ".dt_bias").float()
    s = a.float() + dt_bias
    softplus = torch.where(s <= SOFTPLUS_THRESHOLD, torch.log(1 + torch.exp(s)), s)
    g = -torch.exp(a_log) * softplus
    beta = torch.sigmoid(b.float()).to(BF16).float()

    group = value_heads // key_heads
    q_heads = q.repeat_interleave(group, dim=1)  # [tokens, value_heads, key_dim]
    k_heads = k.repeat_interleave(group, dim=1)
    state = torch.zeros(value_heads, value_dim, key_dim, dtype=torch.float32)
    core = torch.zeros(tokens, value_heads, value_dim, dtype=torch.float32)
    for t in range(tokens):
        state = state * torch.exp(g[t])[:, None, None]
        u = (v[t] - (state * k_heads[t][:, None, :]).sum(-1)) * beta[t][:, None]
        state = state + u[:, :, None] * k_heads[t][:, None, :]
        core[t] = (state * q_heads[t][:, None, :]).sum(-1)
    core = core.to(BF16)

    normed = rms_norm_gated(core.reshape(-1, value_dim), z.reshape(-1, value_dim),
                            checkpoint.tensor(layer + ".norm.weight"), eps)
    normed = normed.reshape(tokens, value_heads * value_dim)
    out = linear(normed, int4_weight(checkpoint, layer + ".out_proj"))

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = [("x", x), ("qkv", qkv), ("z", z), ("a", a), ("b", b), ("conv", conv), ("g", g),
             ("beta", beta), ("core", core), ("normed", normed), ("out", out), ("state", state)]
    for name, value in saved:
        np.save(out_dir / f"{layer}.{name}.npy", value.float().contiguous().numpy())
    print(f"{out_dir}/{layer}.{{{','.join(name for name, _ in saved)}}}.npy: {tokens} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
