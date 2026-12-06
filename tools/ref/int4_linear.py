"""Reference for int4_linear: y = x W^T for one int4 linear layer, on the CPU in float32.

The weights are dequantized by compressed-tensors itself, with the F16 scales first rounded to
bf16 and the products in bf16, which is what vLLM hands Marlin. x is random bf16 from a fixed
seed. Writes x as float32 (exactly the bf16 values) and y as float32, both .npy, so tests can
take any number of leading rows.

usage: int4_linear.py <model_dir> <layer> <rows> <out_dir>
  layer is the module name, for example model.language_model.layers.0.mlp.down_proj
"""

import sys
from pathlib import Path

# Run with -I, which leaves this script's directory off sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from checkpoint import Checkpoint, int4_weight  # noqa: E402

SEED = 20261205


def main() -> int:
    if len(sys.argv) != 5:
        print(__doc__, file=sys.stderr)
        return 2
    model_dir = Path(sys.argv[1])
    layer = sys.argv[2]
    rows = int(sys.argv[3])
    out_dir = Path(sys.argv[4])

    weight = int4_weight(Checkpoint(model_dir), layer)
    out_features, in_features = weight.shape

    generator = torch.Generator().manual_seed(SEED)
    x = torch.randn(rows, in_features, generator=generator).to(torch.bfloat16)
    y = x.float() @ weight.float().t()

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{layer}.x.npy", x.float().numpy())
    np.save(out_dir / f"{layer}.y.npy", y.numpy())
    print(f"{out_dir}/{layer}.{{x,y}}.npy: [{rows}, {in_features}] -> [{rows}, {out_features}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
