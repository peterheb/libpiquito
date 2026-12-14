"""A .safetensors checkpoint as numpy arrays, with no dependency but numpy.

The format is a little-endian u64, that many bytes of JSON saying each
tensor's dtype, shape and byte range, and the bytes. A sharded checkpoint has
model.safetensors.index.json beside its shards. Everything is mapped, not
read, so a 4.7 GB checkpoint costs the tensors actually asked for.
"""

import json
import os
import struct

import numpy as np

DTYPES = {
    "F16": np.float16,
    "F32": np.float32,
    "F64": np.float64,
    "I8": np.int8,
    "U8": np.uint8,
    "I32": np.int32,
    "I64": np.int64,
}


class _File:
    def __init__(self, path):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if n > os.path.getsize(path) - 8:
                raise ValueError("%s: its header runs past its end" % path)
            self.head = json.loads(f.read(n))
        self.head.pop("__metadata__", None)
        self.base = 8 + n
        self.map = np.memmap(path, np.uint8, "r")


class Checkpoint:
    """The tensors of `model.safetensors` in a directory, or of the shards
    its index names; `get` gives float32."""

    def __init__(self, directory):
        index = os.path.join(directory, "model.safetensors.index.json")
        self.where = {}
        if os.path.exists(index):
            with open(index, encoding="utf-8") as f:
                names = sorted(set(json.load(f)["weight_map"].values()))
        else:
            names = ["model.safetensors"]
        self.paths = [os.path.join(directory, s) for s in names]
        for p in self.paths:
            f = _File(p)
            for k in f.head:
                self.where[k] = f

    def names(self):
        return list(self.where)

    def shape(self, name):
        return tuple(self.where[name].head[name]["shape"])

    def get(self, name):
        """float32. A bfloat16 is the top half of a float32, so this is
        exact, and no rounding here reaches the file."""
        f = self.where[name]
        d = f.head[name]
        a, b = d["data_offsets"]
        raw = f.map[f.base + a : f.base + b]
        if d["dtype"] == "BF16":
            u = np.frombuffer(raw, "<u2").astype(np.uint32) << 16
            return u.view(np.float32).reshape(d["shape"])
        a = np.frombuffer(raw, DTYPES[d["dtype"]]).reshape(d["shape"])
        return a.astype(np.float32)
