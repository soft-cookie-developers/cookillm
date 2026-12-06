"""Reference for the Marlin scale layout: one layer's scales as vLLM hands them to Marlin.

Rounds the checkpoint's F16 scales [out, groups] to bf16, transposes them to [groups, out] as
vLLM's weight loader does, and reorders them with vLLM's own marlin_permute_scales(). Imports
vLLM on the CPU only. Writes float32 [groups, out] (exactly the bf16 values) as .npy.

usage: marlin_scales.py <model_dir> <layer> <out.npy>
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_permute_scales

GROUP_SIZE = 128


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    model_dir = Path(sys.argv[1])
    layer = sys.argv[2]
    out_path = Path(sys.argv[3])

    weight_map = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(model_dir / weight_map[layer + ".weight_scale"], framework="pt",
                   device="cpu") as f:
        scale = f.get_tensor(layer + ".weight_scale")
    out_features, groups = scale.shape
    in_features = groups * GROUP_SIZE

    marlin = marlin_permute_scales(scale.to(torch.bfloat16).t().contiguous(), size_k=in_features,
                                   size_n=out_features, group_size=GROUP_SIZE)
    assert marlin.shape == (groups, out_features), marlin.shape
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, marlin.float().numpy())
    print(f"{out_path}: {layer} scales [{groups}, {out_features}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
