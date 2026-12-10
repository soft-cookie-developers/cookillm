"""Reference for the int8 lm_head: logits = x W^T with W dequantized as vLLM's Marlin kernel uses
it, each weight bf16(q * scale) with the scale first rounded to bf16, and float32 sums rounded to
bf16 once. x is random bf16 at the scale of a normed hidden state. Writes x and the logits as
float32 .npy.

usage: lm_head.py <model_dir> <rows> <out_dir>
"""

import sys
from pathlib import Path

# Run with -I, which leaves this script's directory off sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from compressed_tensors.compressors.pack_quantized.helpers import (  # noqa: E402
    unpack_from_int32)
from compressed_tensors.quantization import QuantizationArgs  # noqa: E402
from compressed_tensors.quantization.lifecycle.forward import dequantize  # noqa: E402

from checkpoint import Checkpoint  # noqa: E402

LAYER = "lm_head"
GROUP_SIZE = 128
SEED = 20261207


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    torch.set_grad_enabled(False)
    checkpoint = Checkpoint(Path(sys.argv[1]))
    rows = int(sys.argv[2])
    out_dir = Path(sys.argv[3])

    packed = checkpoint.tensor(LAYER + ".weight_packed")
    scale = checkpoint.tensor(LAYER + ".weight_scale")
    shape = torch.Size(checkpoint.tensor(LAYER + ".weight_shape").tolist())
    args = QuantizationArgs(num_bits=8, group_size=GROUP_SIZE, symmetric=True, type="int",
                            strategy="group")
    q = unpack_from_int32(packed, 8, shape, packed_dim=1)
    weight = dequantize(q, scale.to(torch.bfloat16), args=args, dtype=torch.bfloat16)

    generator = torch.Generator().manual_seed(SEED)
    x = torch.randn(rows, shape[1], generator=generator).to(torch.bfloat16)
    logits = (x.float() @ weight.float().t()).to(torch.bfloat16)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{LAYER}.x.npy", x.float().numpy())
    np.save(out_dir / f"{LAYER}.y.npy", logits.float().numpy())
    print(f"{out_dir}/{LAYER}.{{x,y}}.npy: {rows} rows of {shape[0]} logits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
