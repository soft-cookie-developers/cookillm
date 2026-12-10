"""References for the RMSNorms of Qwen3.5 on the CPU, with weights from the checkpoint and random
bf16 inputs.

  rms_norm        Qwen3_5RMSNorm from transformers, out = bf16(x / rms(x) * (1 + w)) in float32,
                  on layers.0.input_layernorm (5120) and layers.3.self_attn.q_norm (256)
  rms_norm_gated  vLLM's fused RMSNormGated (norm before gate), out = bf16(x / rms(x) * w *
                  silu(gate)) in float32, rounded once, on layers.0.linear_attn.norm (128).
                  transformers' Qwen3_5RMSNormGated rounds three times; vLLM, which serves the
                  model, rounds once, and the engine follows vLLM.
  add_rms_norm    vLLM's fused_add_rms_norm, which every decoder layer and the final norm run:
                  sum = x + residual in float32, residual_out = bf16(sum), and
                  y = bf16(sum / rms(sum) * (1 + w)) from the unrounded sum, on
                  layers.0.post_attention_layernorm and the final norm (5120).

Writes <name>.x.npy, <name>.y.npy, for the gated norm <name>.gate.npy and for the fused add
<name>.residual.npy and <name>.residual_out.npy, all float32.

usage: norms.py <model_dir> <out_dir>
"""

import sys
from pathlib import Path

# Run with -I, which leaves this script's directory off sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm  # noqa: E402

from checkpoint import Checkpoint  # noqa: E402

SEED = 20261205
ROWS = 37
NORMS = [
    ("rms_norm", "model.language_model.layers.0.input_layernorm"),
    ("rms_norm", "model.language_model.layers.3.self_attn.q_norm"),
    ("rms_norm_gated", "model.language_model.layers.0.linear_attn.norm"),
    ("add_rms_norm", "model.language_model.layers.0.post_attention_layernorm"),
    ("add_rms_norm", "model.language_model.norm"),
]


def add_rms_norm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
                 eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """vLLM's fused_add_rms_norm as GemmaRMSNorm calls it, with weight 1 + w in float32."""
    total = x.float() + residual.float()
    variance = total.pow(2).mean(-1, keepdim=True)
    y = total * torch.rsqrt(variance + eps) * (weight.float() + 1.0)
    return y.to(torch.bfloat16), total.to(torch.bfloat16)


def rms_norm_gated(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor,
                   eps: float) -> torch.Tensor:
    """vLLM's RMSNormGated with norm before gate: float32 throughout, rounded once."""
    x = x.float()
    rstd = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    z = gate.float()
    return (x * rstd * weight.float() * (z * torch.sigmoid(z))).to(torch.bfloat16)


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    torch.set_grad_enabled(False)
    checkpoint = Checkpoint(Path(sys.argv[1]))
    out_dir = Path(sys.argv[2])
    eps = checkpoint.text_config()["rms_norm_eps"]
    out_dir.mkdir(parents=True, exist_ok=True)

    generator = torch.Generator().manual_seed(SEED)
    for kind, layer in NORMS:
        weight = checkpoint.tensor(layer + ".weight")
        dim = weight.shape[0]
        # A spread of row magnitudes, including small ones where eps matters.
        magnitude = torch.logspace(-4, 2, ROWS)[:, None]
        x = (torch.randn(ROWS, dim, generator=generator) * magnitude).to(torch.bfloat16)
        if kind == "rms_norm":
            module = Qwen3_5RMSNorm(dim, eps=eps)
            module.weight.data = weight.clone()
            y = module.to(torch.bfloat16)(x)
        elif kind == "add_rms_norm":
            # The residual stream grows over the layers, so it is larger than the update.
            residual = (torch.randn(ROWS, dim, generator=generator) * magnitude * 8).to(
                torch.bfloat16)
            y, residual_out = add_rms_norm(x, residual, weight, eps)
            np.save(out_dir / f"{layer}.residual.npy", residual.float().numpy())
            np.save(out_dir / f"{layer}.residual_out.npy", residual_out.float().numpy())
        else:
            gate = (torch.randn(ROWS, dim, generator=generator) * 3).to(torch.bfloat16)
            y = rms_norm_gated(x, gate, weight, eps)
            np.save(out_dir / f"{layer}.gate.npy", gate.float().numpy())
        assert y.dtype == torch.bfloat16, y.dtype
        np.save(out_dir / f"{layer}.x.npy", x.float().numpy())
        np.save(out_dir / f"{layer}.y.npy", y.float().numpy())
        print(f"{out_dir}/{layer}: {kind} [{ROWS}, {dim}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
