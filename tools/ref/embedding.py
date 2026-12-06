"""Reference for the int8 embedding lookup: rows of embed_tokens dequantized by compressed-tensors.

The table is pack-quantized int8 in groups of 128 with bf16 scales, so each value is
bf16(q * scale). Writes the token ids and the looked-up rows as float32 .npy (ids are exact in
float32, which holds integers up to 2^24).

usage: embedding.py <model_dir> <out_dir>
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

LAYER = "model.language_model.embed_tokens"
GROUP_SIZE = 128
SEED = 20261205


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    checkpoint = Checkpoint(Path(sys.argv[1]))
    out_dir = Path(sys.argv[2])

    packed = checkpoint.tensor(LAYER + ".weight_packed")
    scale = checkpoint.tensor(LAYER + ".weight_scale")
    vocab, hidden = checkpoint.tensor(LAYER + ".weight_shape").tolist()

    generator = torch.Generator().manual_seed(SEED)
    # The first and last rows, a repeat, and random rows.
    ids = torch.cat([torch.tensor([0, vocab - 1, 1, 0]),
                     torch.randint(0, vocab, (60,), generator=generator)])
    q = unpack_from_int32(packed[ids], 8, torch.Size([len(ids), hidden]), packed_dim=1)
    args = QuantizationArgs(num_bits=8, type="int", symmetric=True, group_size=GROUP_SIZE,
                            strategy="group")
    rows = dequantize(q, scale[ids], args=args, dtype=torch.bfloat16)
    assert rows.dtype == torch.bfloat16

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embed_tokens.ids.npy", ids.float().numpy())
    np.save(out_dir / "embed_tokens.rows.npy", rows.float().numpy())
    print(f"{out_dir}/embed_tokens.{{ids,rows}}.npy: {len(ids)} rows of {hidden}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
