"""Same moment, other look. Replays the recorded actions of the normal trials of a finished run and draws every third moment in several looks.

  python -m wsp.pairs SOURCE_RUN OUT_DIR GPU_SECONDS_ALREADY_SPENT

Only pictures differ between the looks of one moment: robot, nut and time are the same. No policy runs here.
Every replay is checked against its record: nut position at every control, and the normal pictures byte by byte.
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

STRIDE = 3
LOOKS = ("normal", "table0.5", "table0.75", "light0.4", "light0.7", "light1.6", "nut130", "nutfar")


def u8(raw, k):
    return np.clip(np.moveaxis(raw[k], 0, -1) * 255 + 0.5, 0, 255).astype(np.uint8)


def worker(source, out, jobs, done):
    try:
        import torch
        torch.set_num_threads(1)
        from scenarios.background import NORMAL, TABLE_MATERIAL, BackgroundRunner
        from vcycle.harness import EXTERNAL, NATIVE_X, WRIST
        env = BackgroundRunner(None, device="cpu").env
        n, m = env.native, env.native.sim.model
        while True:
            name = jobs.get()
            if name is None:
                return
            rows = [json.loads(l) for l in open(source / "trace" / f"{name}.jsonl")]
            steps, seed = [r for r in rows if "control" in r], rows[-1]["env_seed"]
            env.configure(dict(x_range=list(NATIVE_X), wrist_gain=1.0, external_gain=1.0, background=NORMAL), seed)
            env.reset()
            aux, pictures, low, at, worst = env.aux, {f"{c}_{k}": [] for c in ("external", "wrist") for k in LOOKS}, [], [], 0.0
            other = {k: env._place_other(d, aux) for k, d in (("nut130", 0.13), ("nutfar", 0.13 + 0.12 * np.random.RandomState(seed).rand()))}
            d = n.sim.data
            env.reset()  # placing the second nut moved it; start again from the clean state

            def draw():
                state = n.sim.get_state()
                for look in LOOKS:
                    kind = "".join(c for c in look if c.isalpha())
                    value = float(look[len(kind):] or 0) if kind in ("table", "light") else None
                    if kind == "table":
                        m.mat_rgba[TABLE_MATERIAL, :3] = env.normal["mat_rgba"][TABLE_MATERIAL, :3] * value
                    if kind == "light":
                        m.light_diffuse[:] = env.normal["light_diffuse"] * value
                        m.light_specular[:] = env.normal["light_specular"] * value
                    if look in other:
                        p, yaw = np.array(other[look]["pos"]) + n.table_offset[:2], other[look]["yaw"]
                        d.set_joint_qpos("RoundNut_joint0", np.r_[p, n.table_offset[2] + 0.0105, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
                    n.sim.forward()
                    raw = env.inner.get_observation()
                    pictures[f"external_{look}"].append(u8(raw, EXTERNAL))
                    pictures[f"wrist_{look}"].append(u8(raw, WRIST))
                    for f in ("mat_rgba", "light_diffuse", "light_specular"):
                        getattr(m, f)[:] = env.normal[f]
                    n.sim.set_state(state)
                n.sim.forward()
                low.append(np.concatenate([raw["robot0_eef_pos"], raw["robot0_eef_quat"], raw["robot0_gripper_qpos"]]))

            draw()
            at.append(0)
            for r in steps:
                env.step(np.array(r["action"]))
                nut = np.array(d.body_xpos[n.obj_body_id["SquareNut"]]) - n.table_offset
                worst = max(worst, float(np.abs(nut - r["truth"]["nut_pos"]).max()))
                if r["control"] % STRIDE == 0:
                    draw()
                    at.append(r["control"])
            z = np.load(source / "frames" / f"{name}.npz")
            same = [float((np.array(pictures[f"{c}_normal"]) == z[f"{c}_raw_u8"][at]).mean()) for c in ("external", "wrist")]
            np.savez(out / f"{name}.npz", low=np.array(low, np.float32), control=np.array(at), **{k: np.array(v) for k, v in pictures.items()})
            done.put(dict(name=name, moments=len(at), nut_error_mm=1000 * worst, same_external=same[0], same_wrist=same[1], success=bool(env.rm.is_success()["task"])))
    except BaseException:
        import traceback
        done.put(dict(crash=traceback.format_exc()[-1500:]))


def main():
    source, out, carry = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
    from vcycle.run import Occupied
    from wsp import paths
    import fcntl
    busy = open(paths.ONE / ".campaign.lock", "a")
    fcntl.flock(busy, fcntl.LOCK_EX | fcntl.LOCK_NB)
    out.mkdir(parents=True)
    (out / "clock.json").write_text(json.dumps(dict(work_start_unix=time.time())))
    (out / "budget.jsonl").write_text(json.dumps(dict(stage="carried over from earlier runs", gpu_s=carry)) + "\n")
    names = [r["run_id"] for r in map(json.loads, open(source / "results.jsonl")) if r["condition"] == "normal" and r["status"] == "SUCCESS"]
    names = sorted(names)
    if len(sys.argv) > 4:
        names = names[:int(sys.argv[4])]
    ctx, rows = mp.get_context("spawn"), []
    with Occupied(out, "pairs", 400) as monitor:
        jobs, done = ctx.Queue(), ctx.Queue()
        p = [ctx.Process(target=worker, args=(source, out, jobs, done), daemon=True) for _ in range(min(12, len(names)))]
        for x in names + [None] * len(p):
            jobs.put(x)
        for x in p:
            x.start()
        try:
            while len(rows) < len(names):
                monitor.check()
                try:
                    r = done.get(timeout=2)
                except Exception:
                    continue
                if "crash" in r:
                    raise RuntimeError(r["crash"])
                rows.append(r)
                print(r, flush=True)
        finally:
            for x in p:
                x.join(10)
                if x.is_alive():
                    x.kill()
    (out / "replays.json").write_text(json.dumps(sorted(rows, key=lambda r: r["name"]), indent=1))
    # usable: the nut stayed within 3 mm of the record at every control, and the replay succeeded too
    (out / "good.json").write_text(json.dumps(sorted(r["name"] for r in rows if r["nut_error_mm"] < 3 and r["success"])))


if __name__ == "__main__":
    main()
