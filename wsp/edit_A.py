"""Rebuild edit_A.npz from the original encoder and kit.FIT. CPU only."""
import os
import builtins
import time
from pathlib import Path

cache = Path(".cache").resolve()
cache.mkdir(exist_ok=True)
for var in ("TMPDIR", "MPLCONFIGDIR", "NUMBA_CACHE_DIR"):
    os.environ[var] = str(cache)
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "8"

import kit
import numpy as np
import torch
from torch.nn import functional as F


def load_original():
    # mujoco_py takes an import lock inside site-packages, read-only here.
    # Redirect only the lock file during import. No simulation is needed.
    old = builtins.open
    def local_lock(f, *args, **kwargs):
        if isinstance(f, (bytes, str, os.PathLike)) and os.path.basename(os.fsdecode(f)) == "mujocopy-buildlock":
            f = cache / "mujocopy-buildlock"
        return old(f, *args, **kwargs)
    try:
        builtins.open = local_lock
        return kit.load()
    finally:
        builtins.open = old


def pictures(D, wrist):
    # Exact evaluation crop and normalization, solely to obtain fitting activations.
    prefix = "wrist_" if wrist else "external_"
    looks = [kit.picture(D[prefix + l][::3 if wrist else 2])[:, :, 4:80, 4:80] for l in kit.LOOKS]
    normal = looks[0]
    if wrist:
        looks.extend([normal * .6, normal * .8])
    else:
        noise = torch.randn(normal.shape, generator=torch.Generator().manual_seed(0))
        looks.append((normal + .1 * noise).clamp(0, 1))
    x = torch.cat(looks).mul_(2).sub_(1)
    return x.contiguous(memory_format=torch.channels_last), len(normal)


def batches(fn, x):
    return torch.cat([fn(t) for t in x.split(128)])


def patches(x, layer):
    k, stride = layer.kernel_size[0], layer.stride[0]
    if k == 1:
        return x[:, :, ::stride, ::stride].permute(0, 2, 3, 1)
    z = F.pad(x, [k // 2] * 4).permute(0, 2, 3, 1)
    return z.unfold(1, k, stride).unfold(2, k, stride)


def match(layer, x, targets, weights, ridge, samples):
    """One weighted least squares solve for a convolution's change.

    Minimize sum_l weight_l ||X_l (W + delta)^T - Y_l||^2 + lambda ||delta||^2.
    targets(j) is the original normal response, with shortcut compensation for conv2.
    """
    w = layer.weight.flatten(1)
    out, d = w.shape
    gram = torch.zeros(d, d, dtype=torch.float64)
    rhs = torch.zeros(d, out, dtype=torch.float64)
    rng = torch.Generator().manual_seed(42)
    n = len(x) // len(weights)
    for j, weight in enumerate(weights):
        a = patches(x[n*j:n*(j+1)], layer)
        y = targets(j).permute(0, 2, 3, 1)
        size = y.shape[1]
        rows = n * size**2
        count = samples // len(weights)
        if count < rows:
            idx = torch.randperm(rows, generator=rng)[:count]
            which = (torch.div(idx, size**2, rounding_mode="trunc"),
                     torch.div(idx, size, rounding_mode="trunc") % size, idx % size)
            a, y = a[which], y[which]
        u = a.reshape(-1, d)
        e = y.reshape(-1, out) - u @ w.T
        gram.add_((u.T @ u).double(), alpha=weight)
        rhs.add_((u.T @ e).double(), alpha=weight)
    gram.diagonal().add_(ridge * gram.diagonal().mean())
    change = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram)).T.float()
    layer.weight.add_(change.reshape_as(layer.weight))


def camera(policy, D, wrist):
    name = "robot0_eye_in_hand_image" if wrist else "agentview_image"
    net = policy.obs_encoder.obs_nets[name].backbone.nets
    # kit.LOOKS order, then wrist gains or external noise. Anchor normal most.
    if wrist:
        weights, ridge = [300, 4, 1, 2, 1, 2, 2, 1, 4, 1], .0007
    else:
        weights, ridge = [22, 8, 1, 2, 1, 2, 7, 3, 3], .012
    x, n = pictures(D, wrist)
    x = batches(net[:4], x)
    teacher = x[:n]
    edits = {}
    for i, j in [(4, 0), (4, 1), (5, 0), (5, 1), (6, 0)]:
        block = net[i][j]
        prefix = f"obs_encoder.obs_nets.{name}.backbone.nets.{i}.{j}."
        def write(conv, suffix, data, target):
            match(conv, data, target, weights, ridge, 180000 if wrist else 360000)
            edits[prefix + suffix + ".weight"] = conv.weight.numpy().copy()

        def hidden(z):
            return block.bn1(block.conv1(z)).relu_()

        def skip(z):
            return block.downsample(z) if block.downsample is not None else z

        # Capture all teacher values before touching this block. Each layer
        # is visited once, with the earlier edited blocks supplying its inputs.
        next_teacher = batches(block, teacher)
        normal_skip = batches(skip, teacher)
        target = batches(block.conv2, batches(hidden, teacher))
        if block.downsample is not None:
            proj = block.downsample[0]
            target_skip = batches(proj, teacher)
            write(proj, "downsample.0", x, lambda _: target_skip)
        if block.downsample is not None or (not wrist and j == 1):
            target_first = batches(block.conv1, teacher)
            write(block.conv1, "conv1", x, lambda _: target_first)

        # Express the shortcut mismatch in pre-GroupNorm units using the
        # teacher's group std and channel scale. The fitted GN stats may differ.
        gn = block.bn2
        groups = gn.num_groups
        std = target.reshape(n, groups, -1).std(2, unbiased=False)
        scale = std.repeat_interleave(gn.num_channels // groups, 1) / gn.weight.clamp(min=.3)
        def compensated(look):
            actual_skip = skip(x[look*n:(look+1)*n])
            return target + scale[:, :, None, None] * (normal_skip - actual_skip)
        write(block.conv2, "conv2", batches(hidden, x), compensated)
        x = batches(block, x)
        teacher = next_teacher
    return edits


def main():
    start = time.monotonic()
    torch.set_num_threads(8)
    torch.manual_seed(42)
    policy, original = load_original()
    D = kit.pairs(kit.FIT)
    edits = camera(policy, D, False)
    edits.update(camera(policy, D, True))
    for k, v in edits.items():
        assert v.dtype == np.float32 and v.shape == original[k].shape and np.isfinite(v).all()
        print(k, "%.4f" % ((torch.from_numpy(v) - original[k]).norm() / original[k].norm()))
    np.savez("edit_A.npz", **edits)
    print("elapsed %.1f s" % (time.monotonic() - start))


if __name__ == "__main__":
    main()
