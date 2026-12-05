"""Reference for int4_linear: y = x W^T for one int4 linear layer, on the CPU in float32.

The weights are dequantized by compressed-tensors itself, with the F16 scales first rounded to
bf16 and the products in bf16, which is what vLLM hands Marlin. x is random bf16 from a fixed
seed. Writes x as float32 (exactly the bf16 values) and y as float32, both .npy, so tests can
take any number of leading rows.

usage: int4_linear.py <model_dir> <layer> <rows> <out_dir>
  layer is the module name, for example model.language_model.layers.0.mlp.down_proj
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
from compressed_tensors.quantization import QuantizationArgs
from compressed_tensors.quantization.lifecycle.forward import dequantize
from safetensors import safe_open

GROUP_SIZE = 128
SEED = 20261205


def read_tensor(model_dir: Path, weight_map: dict, name: str) -> torch.Tensor:
    with safe_open(model_dir / weight_map[name], framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def main() -> int:
    if len(sys.argv) != 5:
        print(__doc__, file=sys.stderr)
        return 2
    model_dir = Path(sys.argv[1])
    layer = sys.argv[2]
    rows = int(sys.argv[3])
    out_dir = Path(sys.argv[4])

    weight_map = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    packed = read_tensor(model_dir, weight_map, layer + ".weight_packed")
    scale = read_tensor(model_dir, weight_map, layer + ".weight_scale")
    out_features, in_features = read_tensor(model_dir, weight_map, layer + ".weight_shape").tolist()

    q = unpack_from_int32(packed, 4, torch.Size([out_features, in_features]), packed_dim=1)
    args = QuantizationArgs(num_bits=4, type="int", symmetric=True, group_size=GROUP_SIZE,
                            strategy="group")
    weight = dequantize(q, scale.to(torch.bfloat16), args=args, dtype=torch.bfloat16)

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
