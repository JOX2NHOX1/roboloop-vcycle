"""Shared by all runs: limits of time and GPU memory, check of the installed sources and of the model file."""
import datetime
import fcntl
import importlib.metadata
import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

T0 = time.time()
ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config/campaign.json").read_text())


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def smi(query="memory.used"):
    return subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits", "-i", "0"], capture_output=True, text=True, check=True).stdout.strip()


class Monitor(threading.Thread):
    """Device memory every 5 s (renderer included) plus every cap that must stop a run: memory, GPU hours, wall hours, last date."""

    def __init__(self, run, limit_s):
        super().__init__(daemon=True)
        c = CFG
        gpu, wall = spent(run)
        self.path, self.stop, self.violation = run / "vram.csv", threading.Event(), ""
        self.cap_mib, self.peak_mib = c["vram_mib_cap"], int(smi())
        self.deadline = min(T0 + c["gpu_occupied_cap_h"] * 3600 - gpu, time.time() + c["wallclock_cap_h"] * 3600 - wall, T0 + limit_s,
                            datetime.datetime.fromisoformat(c["experiment_stop"]).timestamp())
        self.beat = time.time()

    def run(self):
        try:
            with open(self.path, "a") as f:
                while True:
                    used = int(smi())
                    self.peak_mib, self.beat = max(self.peak_mib, used), time.time()
                    f.write(f"{now()},{used}\n")
                    f.flush()
                    if used > self.cap_mib or time.time() > self.deadline:  # also stops loading and calibration
                        self.violation = f"cap reached: {used} MiB, {time.time() - self.deadline:.0f} s past the time cap"
                        os.kill(os.getpid(), signal.SIGTERM)
                        if not self.stop.wait(120):  # the slot is already in started.jsonl
                            os._exit(3)
                        return
                    if self.stop.wait(5):
                        return
        except Exception as e:
            self.violation = f"memory monitor stopped: {e}"

    def check(self, torch_peak_mib=0.0):
        from vcycle.harness import Fatal
        if max(self.peak_mib, torch_peak_mib) > self.cap_mib:
            self.violation = f"GPU memory over cap: device {self.peak_mib}, torch {torch_peak_mib:.0f} MiB"
        elif time.time() > self.deadline:
            self.violation = "time cap reached"
        elif time.time() - self.beat > 60:
            self.violation = "memory monitor silent"
        if self.violation:
            raise Fatal(self.violation)


class Occupied:
    """One GPU process at a time. Each is charged from interpreter start to exit, failed runs included."""

    def __init__(self, run, stage, limit_s=float("inf")):
        self.run, self.stage, self.limit_s = Path(run), stage, limit_s

    def __enter__(self):
        self.lock = open("/tmp/roboloop_vcycle_gpu.lock", "w")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.monitor = Monitor(self.run, self.limit_s)
        self.monitor.check()
        self.monitor.start()
        return self.monitor

    def __exit__(self, kind, value, tb):
        self.monitor.stop.set()
        with (self.run / "budget.jsonl").open("a") as f:
            f.write(json.dumps(dict(stage=self.stage, start=T0, end=time.time(), gpu_s=time.time() - T0, peak_mib=self.monitor.peak_mib, error=repr(value) if value else "")) + "\n")


def spent(run):
    path = Path(run) / "budget.jsonl"
    rows = [json.loads(l) for l in path.open()] if path.exists() else []
    clock = json.loads((Path(run) / "clock.json").read_text())
    return sum(r["gpu_s"] for r in rows), time.time() - clock["work_start_unix"]


def packages():
    return sorted({f"{d.metadata['Name'].lower().replace('_', '-')}=={d.version}" for d in importlib.metadata.distributions()})


def sources():
    """Checks the imported upstream code against config/source_pins.json and the installed packages against env/installed.txt."""
    import diffusion_policy.gym_util.multistep_wrapper as tri
    import mujoco_py
    import pytorch3d
    import robomimic
    import robosuite
    from vcycle.harness import file_sha
    pins = json.loads((ROOT / "config/source_pins.json").read_text())
    base = {"tri": Path(tri.__file__).resolve().parents[1], "robosuite": Path(robosuite.__file__).resolve().parent, "robomimic": Path(robomimic.__file__).resolve().parent, "pytorch3d": Path(pytorch3d.__file__).resolve().parent}

    def git(d, *args):
        return subprocess.run(["git", "-C", str(d), *args], capture_output=True, text=True, check=True).stdout.strip()

    commits = {("stochastic_verification" if k == "tri" else k): git(d, "rev-parse", "HEAD") for k, d in base.items()}
    changed = {k: git(d, "diff", "HEAD", "--diff-filter=AM", "--name-only") for k, d in base.items()}
    files = {f: file_sha(base[f.split(":")[0]] / f.split(":")[1]) for f in pins["files"]}
    listed = [l for l in (ROOT / "env/installed.txt").read_text().splitlines() if l and l[0] != "#"]
    if commits != pins["commits"] or files != pins["files"] or any(changed.values()) or packages() != listed:
        raise SystemExit(f"pinned sources or packages differ: {commits} {changed} {sorted(set(packages()) ^ set(listed))}")
    m = Path(mujoco_py.__file__).parent
    return dict(commits=commits, files=files, packages=len(listed), mujoco_py_builder_sha256=file_sha(m / "builder.py"), mujoco_py_binary_sha256=file_sha(mujoco_py.cymj.__file__))


def verify_checkpoint(path, expected=None):
    """Before anything is unpickled: size, fixed data.pkl hash and, once known, the full hash."""
    from vcycle.harness import file_sha
    c = CFG
    size, pkl = os.path.getsize(path), data_pkl_sha(path)
    if size != c["checkpoint_expected_bytes"] or pkl != c["checkpoint_data_pkl_sha256"]:
        raise SystemExit("checkpoint size or data.pkl hash differs from the public file")
    digest = file_sha(path)
    if expected and digest != expected:
        raise SystemExit("checkpoint differs from the one that passed gate 1")
    return dict(url=c["checkpoint_url"], bytes=size, sha256=digest, static_data_pkl_sha256=pkl)


def data_pkl_sha(path):
    import hashlib
    import zipfile
    z = zipfile.ZipFile(path)
    return hashlib.sha256(z.read(next(n for n in z.namelist() if n.endswith("/data.pkl")))).hexdigest()
