"""Reference for dequantize_ggml: rows of real GGUF tensors, dequantized to float32 by gguf-py.

gguf-py is llama.cpp's own Python reader, with numpy dequantization written apart from the C code,
so the reference does not come from our reading of the formats. For each block type in the
checkpoint (other than the plain F32 and BF16), takes the first tensor of that type by name and
dequantizes its first and last ROWS rows (rows as ggml lays them out: ne0 elements each, over all
higher dimensions). Writes <out_dir>/<TYPE>.npy, float32 [2 * ROWS, ne0], and <TYPE>.json naming
the tensor and the row ranges.

usage: dequant_gguf.py <gguf-py dir> <first .gguf file> <out_dir>
"""

import json
import sys
from pathlib import Path

ROWS = 16


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    sys.path.insert(0, sys.argv[1])
    import numpy as np
    from gguf import GGMLQuantizationType, GGUFReader
    from gguf.quants import dequantize

    reader = GGUFReader(sys.argv[2])
    out_dir = Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)

    plain = {GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.BF16}
    first_of_type = {}
    for tensor in sorted(reader.tensors, key=lambda t: t.name.encode("utf-8")):
        if tensor.tensor_type not in plain:
            first_of_type.setdefault(tensor.tensor_type, tensor)

    for qtype, tensor in sorted(first_of_type.items(), key=lambda item: item[0].name):
        ne0 = int(tensor.field.parts[3][0])
        rows = tensor.data.reshape((-1, tensor.data.shape[-1]))
        total = rows.shape[0]
        ranges = [(0, ROWS), (total - ROWS, total)]
        values = np.concatenate([dequantize(rows[a:b], qtype) for a, b in ranges], axis=0)
        assert values.shape == (2 * ROWS, ne0), values.shape
        np.save(out_dir / f"{qtype.name}.npy", values.astype(np.float32))
        (out_dir / f"{qtype.name}.json").write_text(
            json.dumps({"tensor": tensor.name, "type": qtype.name, "cols": ne0,
                        "row_ranges": ranges}, indent=1) + "\n")
        print(f"{qtype.name}: {tensor.name} rows {ranges} of {total}, {ne0} columns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
