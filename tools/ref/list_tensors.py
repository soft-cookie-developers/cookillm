#!/usr/bin/env python3
"""Print a model directory's tensor listing in the same format as `cookillm-inspect --tensors`.

Reads only the safetensors headers, with the standard library: no torch, no safetensors package.
The C++ loader is checked against this output byte for byte.

    tensor <name> <dtype> [<d0>,<d1>,...] <shard file> <absolute byte offset> <nbytes>
    shard <file> size <bytes> header <bytes> tensors <count> data <bytes>
    dtype <dtype> count <count> bytes <bytes>
    total count <count> bytes <bytes>
"""

import json
import os
import struct
import sys


def read_header(path):
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    return length, header


def shard_names(model_dir):
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            return sorted(set(json.load(f)["weight_map"].values()))
    return ["model.safetensors"]


def byte_key(name):
    # Order names by their UTF-8 bytes, as std::string comparison does.
    return name.encode("utf-8")


def main():
    if len(sys.argv) != 2:
        print("usage: list_tensors.py <model_dir>", file=sys.stderr)
        return 2
    model_dir = sys.argv[1]

    tensors = []
    shard_lines = []
    for shard in shard_names(model_dir):
        path = os.path.join(model_dir, shard)
        length, header = read_header(path)
        data_offset = 8 + length
        data = 0
        for name, entry in header.items():
            begin, end = entry["data_offsets"]
            tensors.append((name, entry["dtype"], entry["shape"], shard, data_offset + begin, end - begin))
            data += end - begin
        shard_lines.append(
            f"shard {shard} size {os.path.getsize(path)} header {length} tensors {len(header)} data {data}"
        )

    out = []
    for name, dtype, shape, shard, offset, nbytes in sorted(tensors, key=lambda t: byte_key(t[0])):
        dims = ",".join(str(d) for d in shape)
        out.append(f"tensor {name} {dtype} [{dims}] {shard} {offset} {nbytes}")
    out.extend(shard_lines)

    by_dtype = {}
    for _, dtype, _, _, _, nbytes in tensors:
        count, total = by_dtype.get(dtype, (0, 0))
        by_dtype[dtype] = (count + 1, total + nbytes)
    for dtype in sorted(by_dtype, key=byte_key):
        count, total = by_dtype[dtype]
        out.append(f"dtype {dtype} count {count} bytes {total}")
    out.append(f"total count {len(tensors)} bytes {sum(t[5] for t in tensors)}")

    sys.stdout.write("\n".join(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
