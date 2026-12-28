"""A copy of the public checkpoint in which only named policy tensors differ. Size, pickle and every other byte stay the same.

  write(original, copy, {tensor name: new values})   names as in policy.state_dict()
  changed(original, copy) -> {name: (relative size of the change, number of changed values)}
"""
import pickle
import shutil
import struct
import sys
import zipfile
import zlib
from pathlib import Path

import dill
import numpy as np
import torch


def twins(name):
    """The file stores the image backbone and the pooling twice, under two names; loading takes the second. Both must get the new values."""
    for a, b in ((".backbone.", ".nets.0."), (".pool.", ".nets.1.")):
        for x, y in ((a, b), (b, a)):
            head, sep, rest = name.partition(x)
            if sep and head.startswith("obs_encoder.obs_nets.") and head.count(".") == 2:
                return (name, head + y + rest)
    return (name,)


class Reader(dill.Unpickler):
    """Reads the structure only: every storage becomes its file name in the archive."""

    def persistent_load(self, pid):
        return dict(kind=pid[1], key=pid[2], numel=pid[4])

    def find_class(self, module, name):
        if module == "torch._utils" and name.startswith("_rebuild_tensor"):
            return lambda storage, offset, size, stride, *_: dict(storage, offset=offset, size=tuple(size), stride=tuple(stride))
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, *_: data
        return super().find_class(module, name)


def table(path):
    """{tensor name: place of its values} of the model the test uses, and the members of the archive."""
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split("/")[0]
    with z.open(f"{root}/data.pkl") as f:
        state = Reader(f).load()["state_dicts"]["model"]
    return {k: dict(v, member=f"{root}/data/{v['key']}") for k, v in state.items()}, {i.filename: i for i in z.infolist()}


def place(f, info):
    f.seek(info.header_offset + 26)
    a, b = struct.unpack("<HH", f.read(4))
    return info.header_offset + 30 + a + b


def checksums(f, info):
    """The two places of a member's checksum: beside its data and in the central directory."""
    f.seek(info.header_offset + 6)
    if struct.unpack("<H", f.read(2))[0] & 8:  # it follows the data
        at = place(f, info) + info.file_size
        f.seek(at)
        first = at + 4 if f.read(4) == b"PK\x07\x08" else at
    else:
        first = info.header_offset + 14
    f.seek(0, 2)
    f.seek(max(0, f.tell() - 2**20))
    base, tail, name = f.tell(), f.read(), info.filename.encode()
    at = tail.find(b"PK\x01\x02")
    while at >= 0:
        n, = struct.unpack("<H", tail[at + 28:at + 30])
        if tail[at + 46:at + 46 + n] == name:
            return first, base + at + 16
        at = tail.find(b"PK\x01\x02", at + 4)
    raise ValueError(f"{info.filename} is not in the central directory")


def write(original, copy, tensors):
    names, members = table(original)
    unknown = set(tensors) - set(names)
    if unknown:
        raise ValueError(f"no such tensors: {sorted(unknown)}")
    given, tensors = tensors, {}
    for k, new in given.items():
        new = np.ascontiguousarray(new.detach().cpu().numpy() if torch.is_tensor(new) else new, dtype=np.float32)
        for t in twins(k):
            if t in given and not np.array_equal(np.asarray(given[t], np.float32), new):
                raise ValueError(f"{k} and {t} are the same tensor but got different values")
            tensors[t] = new
    shutil.copyfile(original, copy)
    with open(copy, "r+b") as f:
        crcs = {}
        for k, new in tensors.items():
            p, info = names[k], members[names[k]["member"]]
            dense = tuple(int(np.prod(p["size"][i + 1:])) for i in range(len(p["size"])))
            if new.shape != p["size"] or p["kind"] is not torch.FloatStorage or p["stride"] != dense or p["offset"] or new.size != p["numel"] or not np.isfinite(new).all():
                raise ValueError(f"{k}: shape {new.shape} instead of {p['size']}, or not a plain float tensor, or not finite")
            f.seek(place(f, info))
            f.write(new.tobytes())
            crcs[p["member"]] = (info, zlib.crc32(new.tobytes()))
        for info, crc in crcs.values():
            for at in checksums(f, info):
                f.seek(at)
                f.write(struct.pack("<I", crc))


def changed(original, copy):
    """{names: (relative size of the change, changed values, values)}. Refuses a copy with any other difference: every byte of both files is compared,
    and only the values of the changed tensors and their checksums may differ."""
    names, members = table(original)
    a, b, out, by, free = zipfile.ZipFile(original), zipfile.ZipFile(copy), {}, {}, []
    for k, v in names.items():
        by.setdefault(v["member"], []).append(k)
    if Path(original).stat().st_size != Path(copy).stat().st_size:
        raise ValueError("the copy has another size")
    A, B = (np.memmap(p, np.uint8, "r") for p in (original, copy))
    with open(original, "rb") as f:
        for m, k in by.items():
            at, n = place(f, members[m]), members[m].file_size
            if not np.array_equal(A[at:at + n], B[at:at + n]):
                x, y = np.frombuffer(a.read(m), np.float32), np.frombuffer(b.read(m), np.float32)  # read() also proves the checksum
                out[" = ".join(k)] = (float(np.linalg.norm(y.astype(np.float64) - x) / max(np.linalg.norm(x.astype(np.float64)), 1e-12)), int((x != y).sum()), int(x.size))
                spots = checksums(f, members[m])
                if any(bytes(B[c:c + 4]) != struct.pack("<I", zlib.crc32(y.tobytes())) for c in spots):
                    raise ValueError(f"{m}: a checksum does not fit the values")
                free += [(at, at + n)] + [(c, c + 4) for c in spots]
    end = 0
    for lo, hi in sorted(free) + [(len(A), len(A))]:
        for i in range(end, lo, 2**26):
            if not np.array_equal(A[i:min(i + 2**26, lo)], B[i:min(i + 2**26, lo)]):
                raise ValueError(f"a byte outside the changed tensors differs, between {i} and {min(i + 2**26, lo)}")
        end = max(end, hi)
    values = lambda k: b.read(names[k]["member"])
    if any(values(t) != values(k) for k in names for t in twins(k) if t != k):
        raise ValueError("the two names of a tensor have different values")
    return out


if __name__ == "__main__":
    for k, v in changed(sys.argv[1], sys.argv[2]).items():
        print(f"{v[0]:.4f} of its size, {v[1]} of {v[2]} values: {k}")
