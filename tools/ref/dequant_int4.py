"""Reference for dequantize_int4: rows of one int4 linear layer, dequantized to float32 on the CPU.

Unpacks with compressed-tensors' own unpack_from_int32 and dequantizes with its dequantize(), so
the reference comes from the library that defines the checkpoint format, not from our reading of
it. Writes a .npy of shape [row_count, in_features].

usage: dequant_int4.py <model_dir> <layer> <row_begin> <row_count> <out.npy>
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


def read_tensor(model_dir: Path, weight_map: dict, name: str) -> torch.Tensor:
    with safe_open(model_dir / weight_map[name], framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def main() -> int:
    if len(sys.argv) != 6:
        print(__doc__, file=sys.stderr)
        return 2
    model_dir = Path(sys.argv[1])
    layer = sys.argv[2]
    row_begin = int(sys.argv[3])
    row_count = int(sys.argv[4])
    out_path = Path(sys.argv[5])

    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    packed = read_tensor(model_dir, weight_map, layer + ".weight_packed")
    scale = read_tensor(model_dir, weight_map, layer + ".weight_scale")
    out_features, in_features = read_tensor(model_dir, weight_map, layer + ".weight_shape").tolist()

    rows = slice(row_begin, row_begin + row_count)
    q = unpack_from_int32(packed[rows], 4, torch.Size([row_count, in_features]), packed_dim=1)
    args = QuantizationArgs(num_bits=4, type="int", symmetric=True, group_size=GROUP_SIZE,
                            strategy="group")
    weight = dequantize(q, scale[rows].float(), args=args, dtype=torch.float32)

    assert weight.shape == (row_count, in_features), weight.shape
    assert out_features >= row_begin + row_count
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, weight.numpy().astype(np.float32))
    print(f"{out_path}: {layer} rows {row_begin}..{row_begin + row_count} of {out_features}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
