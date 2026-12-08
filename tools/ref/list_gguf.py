#!/usr/bin/env python3
"""Print a GGUF checkpoint's listing in the same format as `cookillm-inspect <first .gguf file>`.

Reads the files with gguf-py from a llama.cpp checkout (it needs numpy), so the C++ parser is
checked against llama.cpp's own reader. Split files are found by llama.cpp's naming,
<prefix>-00001-of-0000N.gguf onwards.

    tensor <name> <type> [<ne0>,<ne1>,...] <file> <absolute byte offset> <nbytes>
    kv <file> <key> <integer type> <value>
    kv <file> <key> BOOL true|false
    kv <file> <key> FLOAT32|FLOAT64 fnv1a64:<hex>
    kv <file> <key> STRING <bytes> fnv1a64:<hex>
    kv <file> <key> ARRAY <element type> <count> fnv1a64:<hex>
    shard <file> size <b> version <v> alignment <a> kv <n> tensors <n> data_offset <b> data <b>
    type <type> count <count> bytes <bytes>
    total count <count> bytes <bytes>

Hashes cover a value's encoding as stored after its type id.

usage: list_gguf.py <gguf-py dir> <first .gguf file>
"""

import os
import re
import sys

INTEGER_TYPES = {"UINT8", "INT8", "UINT16", "INT16", "UINT32", "INT32", "UINT64", "INT64"}


def fnv1a64(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"fnv1a64:{h:016x}"


def shard_paths(gguf, first):
    reader = gguf.GGUFReader(first)
    field = reader.fields.get("split.count")
    if field is None:
        return [first]
    count = int(field.contents())
    match = re.fullmatch(r"(.*)-00001-of-(\d{5,})\.gguf", first)
    if match is None or int(match.group(2)) != count:
        raise SystemExit(f"{first}: split.count is {count} but the name does not match")
    return [f"{match.group(1)}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]


def kv_line(file_name, reader, key, field):
    type_name = field.types[0].name
    # parts: key length, key, value type, then the value's encoding.
    begin = field.offset + sum(int(p.nbytes) for p in field.parts[:3])
    end = field.offset + sum(int(p.nbytes) for p in field.parts)
    encoding = reader.data[begin:end].tobytes()
    if type_name == "BOOL":
        value = "true" if field.contents() else "false"
    elif type_name in INTEGER_TYPES:
        value = str(int(field.contents()))
    elif type_name == "STRING":
        value = f"{len(field.parts[-1])} {fnv1a64(encoding)}"
    elif type_name == "ARRAY":
        value = f"{field.types[-1].name} {len(field.data)} {fnv1a64(encoding)}"
    else:
        value = fnv1a64(encoding)
    return f"kv {file_name} {key} {type_name} {value}"


def byte_key(name):
    # Order names by their UTF-8 bytes, as std::string comparison does.
    return name.encode("utf-8")


def main():
    if len(sys.argv) != 3:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    sys.path.insert(0, sys.argv[1])
    import gguf

    tensors = []
    kv_lines = []
    shard_lines = []
    for path in shard_paths(gguf, sys.argv[2]):
        reader = gguf.GGUFReader(path)
        name = os.path.basename(path)
        keys = [k for k in reader.fields if not k.startswith("GGUF.")]
        kv_lines.extend(kv_line(name, reader, k, reader.fields[k]) for k in keys)
        data = 0
        for t in reader.tensors:
            tensors.append((t.name, t.tensor_type.name, [int(d) for d in t.field.parts[3]], name,
                            t.data_offset, t.n_bytes))
            data += t.n_bytes
        version = int(reader.fields["GGUF.version"].contents())
        shard_lines.append(
            f"shard {name} size {os.path.getsize(path)} version {version} alignment "
            f"{reader.alignment} kv {len(keys)} tensors {len(reader.tensors)} data_offset "
            f"{reader.data_offset} data {data}"
        )

    out = []
    for name, type_name, dims, file_name, offset, nbytes in sorted(tensors, key=lambda t: byte_key(t[0])):
        out.append(f"tensor {name} {type_name} [{','.join(str(d) for d in dims)}] {file_name} {offset} {nbytes}")
    out.extend(kv_lines)
    out.extend(shard_lines)

    by_type = {}
    for _, type_name, _, _, _, nbytes in tensors:
        count, total = by_type.get(type_name, (0, 0))
        by_type[type_name] = (count + 1, total + nbytes)
    for type_name in sorted(by_type, key=byte_key):
        count, total = by_type[type_name]
        out.append(f"type {type_name} count {count} bytes {total}")
    out.append(f"total count {len(tensors)} bytes {sum(t[5] for t in tensors)}")

    sys.stdout.write("\n".join(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
