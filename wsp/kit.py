"""CPU helpers for editing the weights of the policy. No GPU, no autograd.

  policy, state = load()             original policy (torch module, eval) and a copy of its state_dict
  apply(policy, {name: tensor})      puts new values into this policy (both names of a shared tensor), returns it
  D = pairs(names)                   recorded normal trials, every third control, in 8 looks. D["external_LOOK"], D["wrist_LOOK"]: uint8 [N,84,84,3];
                                     D["low"]: [N,9] = eef_pos(3), eef_quat(4), gripper(2); D["trial"], D["control"]
  K = keep(condition, trials, every) recorded pictures and hand pose of a single-item condition of the finished test (the run was driven by the original policy)
  features(policy, ext, wrist, low)  [N,137] output of the image encoder (64 external, 64 wrist, 9 low). gain=, noise= change the picture the policy gets
  actions(policy, cond, seed)        [N,8,10] executed actions for conditions [N,274] = features of two successive moments, 10 deterministic denoising steps (steps=100: the real sampler, slow)
  FIT, TEST                          names of the replayed trials for fitting and for checking
"""
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from wsp import paths  # noqa: E402
from wsp.ckpt import twins  # noqa: E402

torch.set_grad_enabled(False)
torch.set_num_threads(16)
CKPT, PAIRS, RUN = str(paths.ORIGINAL), str(paths.ONE / "runs/pairs1"), str(paths.MAIN1)
LOOKS = ("normal", "table0.5", "table0.75", "light0.4", "light0.7", "light1.6", "nut130", "nutfar")
_good = json.load(open(f"{PAIRS}/good.json"))
FIT, TEST = [n for i, n in enumerate(_good) if i % 4], _good[::4]


def load():
    from vcycle.harness import load_policy
    policy, _ = load_policy(CKPT, "cpu")
    return policy, {k: v.clone() for k, v in policy.state_dict().items()}


def apply(policy, tensors):
    own = policy.state_dict()
    for k, v in tensors.items():
        v = torch.as_tensor(np.asarray(v), dtype=torch.float32)
        assert own[k].shape == v.shape and torch.isfinite(v).all(), k
        for t in twins(k):
            own[t].copy_(v)
    return policy


def pairs(names, looks=LOOKS):
    out = {}
    for n in names:
        z = np.load(f"{PAIRS}/{n}.npz")
        for k in ["low"] + [f"{c}_{l}" for c in ("external", "wrist") for l in looks]:
            out.setdefault(k, []).append(z[k])
        out.setdefault("control", []).append(z["control"])
        out.setdefault("trial", []).append(np.full(len(z["low"]), int(n.split("_")[1])))
    return {k: np.concatenate(v) for k, v in out.items()}


def keep(condition, trials=range(20), every=10):
    if condition.startswith("ai_"):
        raise ValueError("the AI scenarios are sealed")
    rows = {r["trial"]: r for r in map(json.loads, open(f"{RUN}/results.jsonl")) if r["condition"] == condition}
    out = {k: [] for k in ("external", "wrist", "low", "trial", "control")}
    for t in trials:
        r = rows.get(t)
        if r is None:
            continue
        z, steps = np.load(f"{RUN}/frames/{r['run_id']}.npz"), [json.loads(l) for l in open(f"{RUN}/{r['trace_path']}")]
        steps = {s["control"]: s["proprio"] for s in steps if "control" in s}
        at = np.arange(every, r["actual_controls"], every)
        out["external"].append(z["external_raw_u8"][at])
        out["wrist"].append(z["wrist_raw_u8"][at])
        out["low"].append(np.array([steps[i]["robot0_eef_pos"] + steps[i]["robot0_eef_quat"] + steps[i]["robot0_gripper_qpos"] for i in at], np.float32))
        out["trial"].append(np.full(len(at), t))
        out["control"].append(at)
    return {k: np.concatenate(v) for k, v in out.items()}


def picture(u8, gain=1.0, noise=0.0, seed=0):
    x = torch.from_numpy(np.asarray(u8)).permute(0, 3, 1, 2).float() / 255 * gain
    return (x + noise * torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))).clamp(0, 1) if noise else x


def features(policy, ext, wrist, low, gain=1.0, noise=0.0, batch=256):
    """gain acts on the wrist picture, noise on the external one, as in the test."""
    out = []
    for i in range(0, len(low), batch):
        l = torch.from_numpy(np.asarray(low[i:i + batch], np.float32))
        o = dict(agentview_image=picture(ext[i:i + batch], 1.0, noise, i), robot0_eye_in_hand_image=picture(wrist[i:i + batch], gain),
                 robot0_eef_pos=l[:, :3], robot0_eef_quat=l[:, 3:7], robot0_gripper_qpos=l[:, 7:])
        out.append(policy.obs_encoder(policy.normalizer.normalize(o)))
    return torch.cat(out)


def actions(policy, cond, seed=0, steps=10):
    """Executed actions. steps=100: the policy's own sampler. Fewer steps: deterministic DDIM on the same network, for comparisons only (the test uses 100).

    Fixed random numbers, the same for every policy and look, so differences come from the condition only.
    """
    cond, T, A, s = torch.as_tensor(cond), policy.horizon, policy.action_dim, policy.noise_scheduler
    torch.manual_seed(seed)
    if steps == 100:
        zero = torch.zeros(len(cond), T, A)
        x = policy.conditional_sample(zero, torch.zeros_like(zero, dtype=torch.bool), global_cond=cond, **policy.kwargs)
    else:
        assert s.config.prediction_type == "epsilon"
        x, bar, ts = torch.randn(len(cond), T, A), s.alphas_cumprod, np.linspace(99, 0, steps).round().astype(int)
        for i, t in enumerate(ts):
            e = policy.model(x, int(t), local_cond=None, global_cond=cond)
            clean = ((x - (1 - bar[t]).sqrt() * e) / bar[t].sqrt()).clamp(-1, 1)
            b = bar[ts[i + 1]] if i + 1 < steps else torch.tensor(1.0)
            e = (x - bar[t].sqrt() * clean) / (1 - bar[t]).sqrt()
            x = b.sqrt() * clean + (1 - b).sqrt() * e
    k = policy.n_obs_steps - 1
    return policy.normalizer["action"].unnormalize(x)[:, k:k + policy.n_action_steps]
