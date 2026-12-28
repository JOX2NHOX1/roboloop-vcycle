"""Turns an edit file into a checked copy of the checkpoint, and makes the control edits.

  python -m wsp.edit apply EDIT.npz COPY.ckpt
  python -m wsp.edit control EDIT.npz random|reversed OUT.npz      same tensors, same size of the change in every tensor
"""
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from vcycle.harness import file_sha, load_policy
from wsp import ckpt, paths

ORIGINAL = str(paths.ORIGINAL)


def original():
    return {k: v.numpy().copy() for k, v in load_policy(ORIGINAL, "cpu")[0].state_dict().items()}


def unique(edit):
    """float32 values, one entry per tensor even if both names are given."""
    out = {}
    for k in sorted(edit):
        v, name = np.asarray(edit[k], np.float32), min(ckpt.twins(k))
        if name in out and not np.array_equal(out[name], v):
            raise SystemExit(f"{k}: two names of one tensor got different values")
        out[name] = v
    return out


def norm(x):
    return float(np.linalg.norm(np.asarray(x, np.float64)))


def main():
    what, source = sys.argv[1], Path(sys.argv[2])
    data = source.read_bytes()  # values and fingerprint come from the same bytes
    edit, state, digest = unique(dict(np.load(io.BytesIO(data)))), original(), hashlib.sha256(data).hexdigest()
    if any(k not in state or not k.startswith(("obs_encoder.", "model.")) or v.shape != state[k].shape or not np.isfinite(v).all() for k, v in edit.items()):
        raise SystemExit("only finite values of existing network weights may change")
    if what == "control":
        mode, target, r, out = sys.argv[3], Path(sys.argv[4]), np.random.RandomState(20261226), {}
        if mode not in ("random", "reversed"):
            raise SystemExit("random or reversed")
        to_edit = to_reverse = size = 0.0
        for k, v in edit.items():  # a single changed cell has only two values of this size; then random can only be the reversed one
            d = v.astype(np.float64) - state[k]
            e = -d if mode == "reversed" else r.standard_normal(d.shape) * (d != 0)  # the same cells
            if (d != 0).sum() == 1:
                e = -d
            out[k] = (state[k] + e * norm(d) / max(norm(e), 1e-30)).astype(np.float32)
            lost = (d != 0) & (out[k] == state[k])  # too small for float32: one step, so that the same cells change
            out[k][lost] = np.nextafter(state[k][lost], np.where(e[lost] < 0, -np.inf, np.inf).astype(np.float32))
            if ((out[k] != state[k]) != (d != 0)).any() or abs(norm(out[k] - state[k].astype(np.float64)) - norm(d)) > 1e-3 * norm(d):
                raise SystemExit(f"{k}: the control does not have the cells and the size of the edit")
            c = out[k] - state[k].astype(np.float64)
            to_edit, to_reverse, size = to_edit + norm(c - d) ** 2, to_reverse + norm(c + d) ** 2, size + norm(d) ** 2
        if mode == "random" and min(to_edit, to_reverse) < 0.1**2 * size:  # over the whole edit
            raise SystemExit("the random control is nearly the edit or its reverse")
        with open(target, "xb") as f:  # nothing is overwritten
            np.savez(f, **out)
        with open(str(target) + ".json", "x") as f:
            f.write(json.dumps(dict(control=mode, control_of=digest, edit_sha256=file_sha(target))))
        return
    if what != "apply":
        raise SystemExit("apply or control")
    copy = Path(sys.argv[3])
    if copy.exists():
        raise SystemExit("this file exists; nothing is overwritten")
    part = Path(str(copy) + ".part")
    try:
        ckpt.write(ORIGINAL, part, edit)
        diff = ckpt.changed(ORIGINAL, part)
        full = {t: v for k, v in edit.items() for t in ckpt.twins(k)}
        if set(k for n in diff for k in n.split(" = ")) != {k for k, v in full.items() if not np.array_equal(v, state[k])}:
            raise SystemExit("other tensors changed than the edit names")
        loaded = {k: v.numpy() for k, v in load_policy(str(part), "cpu")[0].state_dict().items()}
        if set(loaded) != set(state) or not all(np.array_equal(loaded[k], full.get(k, state[k])) for k in state):
            raise SystemExit("the loaded policy is not the original with this edit")
        note = Path(str(source) + ".json")
        note = json.loads(note.read_text()) if note.exists() else dict(control=None, control_of=None, edit_sha256=digest)
        if note["edit_sha256"] != digest:
            raise SystemExit("the note beside the edit belongs to another file")
        weights = [k for k in state if k.startswith(("obs_encoder.", "model.")) and k == min(ckpt.twins(k))]
        info = dict(note, edit=source.name, checkpoint_sha256=file_sha(part), tensors=sum(not np.array_equal(v, state[k]) for k, v in edit.items()), values_changed=int(sum((v != state[k]).sum() for k, v in edit.items())),
                    values_total=int(sum(state[k].size for k in weights)), relative_change=np.sqrt(sum(norm(v.astype(np.float64) - state[k]) ** 2 for k, v in edit.items())) / np.sqrt(sum(norm(state[k]) ** 2 for k in weights)), per_tensor=diff)
        with open(str(copy) + ".json", "x") as f:
            f.write(json.dumps(info, indent=1))
        os.link(part, copy)  # fails if the file exists
    finally:
        part.unlink(missing_ok=True)
    print({k: v for k, v in info.items() if k != "per_tensor"})


if __name__ == "__main__":
    main()
