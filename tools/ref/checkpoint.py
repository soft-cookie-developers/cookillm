"""Reading single tensors and the text config from the checkpoint, shared by the reference
scripts."""

import json
from pathlib import Path

import torch
from safetensors import safe_open


class Checkpoint:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        index = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.weight_map = index["weight_map"]

    def tensor(self, name: str) -> torch.Tensor:
        with safe_open(self.model_dir / self.weight_map[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    def text_config(self) -> dict:
        config = json.loads((self.model_dir / "config.json").read_text())
        return config.get("text_config", config)


def int4_weight(checkpoint: Checkpoint, layer: str, group_size: int = 128) -> torch.Tensor:
    """The bf16 weight [out, in] of a pack-quantized int4 linear layer, dequantized by
    compressed-tensors with the scales first rounded to bf16, which is what Marlin multiplies
    with."""
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
    from compressed_tensors.quantization import QuantizationArgs
    from compressed_tensors.quantization.lifecycle.forward import dequantize

    packed = checkpoint.tensor(layer + ".weight_packed")
    scale = checkpoint.tensor(layer + ".weight_scale")
    out_features, in_features = checkpoint.tensor(layer + ".weight_shape").tolist()
    q = unpack_from_int32(packed, 4, torch.Size([out_features, in_features]), packed_dim=1)
    args = QuantizationArgs(num_bits=4, type="int", symmetric=True, group_size=group_size,
                            strategy="group")
    return dequantize(q, scale.to(torch.bfloat16), args=args, dtype=torch.bfloat16)
