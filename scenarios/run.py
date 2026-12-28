"""Runs the scenario campaign on one GPU: one policy process, several simulator processes.

  python -m scenarios.run plan    --run RUN --suite SUITE_DIR --seed SEED --carry-s GPU_SECONDS_ALREADY_SPENT
  python -m scenarios.run lock    --run RUN --checkpoint latest.ckpt
  python -m scenarios.run execute --run RUN --checkpoint latest.ckpt --workers 12

Order inside execute is fixed: normal condition; stop if it succeeds in less than 40 %; single items; 20 more trials for every single
item on HOLD after its first 20; AI scenarios. A slot is never retried: one that was started and has no result is TECH_INVALID.
A simulator process writes its own row to disk before it reports, so a crash elsewhere loses nothing. Execute may be called again.
"""
import argparse
import ctypes
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import queue
import signal
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from scenarios import judge
from scenarios.odd import Odd

FILES = ["config/odd_nut.yaml", "scenarios/odd.py", "scenarios/generate.py", "scenarios/background.py", "scenarios/serve.py", "scenarios/run.py", "scenarios/judge.py", "vcycle/harness.py", "vcycle/run.py",
         "config/campaign.json", "config/env_args_square_ph_abs_source.json", "config/source_pins.json", "env/installed.txt"]
NORMAL, FIRST, FULL = 60, 20, 40
SLOT_LIMIT_S = 1800  # for one trial; the campaign stops when a trial takes longer
RECORDS = (("trace", "jsonl"), ("videos", "mp4"), ("frames", "npz"), ("readbacks", "json"), ("timing", "json"))
CLEANUP_S = 120  # GPU seconds kept free for ending all processes
STOPS = []  # the stop flags of this process
CHILDREN = "/tmp/roboloop_scenario_children.lock"  # held shared by every child process as long as it lives


def cut_torn_line(f):
    """A process killed while writing leaves half a line at the end; the next writer removes it."""
    f.seek(0)
    data = f.read()
    if data and not data.endswith(b"\n"):
        f.truncate(data.rfind(b"\n") + 1)


def append(path, row):
    with open(path, "ab+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        cut_torn_line(f)
        f.write((json.dumps(row, allow_nan=False) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())


def lines(path):
    """Complete lines only."""
    return [json.loads(x) for x in open(path) if x.endswith("\n")] if Path(path).exists() else []


def write(path, obj):
    """All or nothing."""
    part = Path(str(path) + ".part")
    with open(part, "w") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    part.replace(path)


def slots(c, lo, hi):
    """Trial i has the same seeds in every condition, so start pose and policy noise are the same."""
    safe = c["name"].replace("=", "_").replace(".", "p").replace("-", "m")
    return [dict(run_id=f"{safe}_{i:02d}", condition=c["name"], kind=c["kind"], trial=i, values=c["trials"][i], env_seed=c["seed"] + i, policy_seed=c["seed"] + 5000 + i) for i in range(lo, min(hi, len(c["trials"])))]


def plan(a):
    from scenarios.generate import check_suite
    odd = Odd()
    suite = check_suite(odd, a.suite)
    c = [dict(name="normal", kind="normal", first=NORMAL, trials=[{}] * NORMAL)]
    for n, i in odd.items.items():
        c += [dict(name=f"{n}={e:g}", kind="single", item=n, first=FIRST, trials=[{n: e}] * FULL) for e in i.ends]
    c += [dict(name="ai_" + s["name"], kind="scenario", title=s["title"], first=FIRST, trials=s["trials"]) for s in suite["scenarios"]]
    for other in a.run.parent.glob("*/plan.json"):  # a new run needs new seeds
        used = json.loads(other.read_text())["conditions"][0].get("seed")
        if used is not None and abs(used - a.seed) < 10000:
            raise SystemExit(f"the seeds overlap with those of {other.parent.name}")
    for x in c:
        x["seed"] = a.seed
        x["trials"] = [odd.complete(t) for t in x["trials"]]
    ids = [s["run_id"] for x in c for s in slots(x, 0, 10**6)]
    if len(set(ids)) != len(ids):
        raise SystemExit("two slots have the same name")
    a.run.mkdir(parents=True)
    for f in ("suite.json", "agent_reply.json"):
        (a.run / f).write_bytes((a.suite / f).read_bytes())
    (a.run / "plan.json").write_text(json.dumps(dict(odd_sha256=odd.sha256, conditions=c), ensure_ascii=False, indent=1) + "\n")
    # the GPU cap is cumulative over the project; the wall clock starts with this plan
    (a.run / "clock.json").write_text(json.dumps(dict(work_start_unix=time.time())) + "\n")
    append(a.run / "budget.jsonl", dict(stage="carried over from earlier runs", gpu_s=a.carry_s))
    append(a.run / "budget.jsonl", dict(stage="kept free for ending all processes", gpu_s=CLEANUP_S))
    print(len(ids), {x["name"]: len(x["trials"]) for x in c})


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def files(run):
    return {**{f: file_sha(ROOT / f) for f in FILES}, **{f: file_sha(run / f) for f in ("plan.json", "suite.json", "agent_reply.json")}}


def rule():
    return dict(limit_percent=judge.LIMIT_PERCENT, z=judge.Z, min_valid=judge.MIN_VALID, normal=NORMAL, first=FIRST, full=FULL, min_normal=judge.MIN_NORMAL)


def lock(a):
    from vcycle.harness import load_policy
    from vcycle.run import dump, now, sources, verify_checkpoint
    dump(a.run / "LOCK.json", dict(time=now(), files=files(a.run), sources=sources(), checkpoint_sha256=verify_checkpoint(a.checkpoint)["sha256"], **{k: v for k, v in load_policy(a.checkpoint, "cpu")[1].items() if k in ("model_state_sha256", "config_sha256")}, workers=a.workers, carried_gpu_s=lines(a.run / "budget.jsonl")[0]["gpu_s"],
                                   rule=rule()))


# ---------------------------------------------------------------- child processes
class Flag:
    """Set by the parent only, read by all, without a lock: a process killed at any moment cannot block the others."""

    def __init__(self, ctx):
        self.v = ctx.RawValue("b", 0)

    def set(self):
        self.v.value = 1

    def is_set(self):
        return bool(self.v.value)


class Memory:
    """What the harness asks before every decision: may this slot go on?"""

    def __init__(self, stop, gate, peak, parent, cap, session, deadline):
        self.stop, self.gate, self.peak, self.parent, self.cap, self.session, self.deadline = stop, gate, peak, parent, cap, session, deadline

    @property
    def peak_mib(self):
        return self.peak.value

    def check(self, torch_peak=0.0):
        from vcycle.harness import Fatal
        if self.stop.is_set() or os.getppid() != self.parent:
            raise Fatal("the campaign was stopped")
        if time.time() > self.deadline:
            raise Fatal("time cap reached")
        if max(torch_peak, self.peak.value) > self.cap:
            raise Fatal(f"GPU memory over cap: {max(torch_peak, self.peak.value):.0f} MiB")


def child(kind, parent, *args):
    """Holds the children's lock for its whole life, so that no new campaign starts while an orphan still uses the GPU."""
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, signal.SIG_IGN)  # the parent asks through `stop`, and kills if that takes too long
    ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: the kernel ends this process with its parent, even if it hangs
    alive = open(CHILDREN, "a")
    fcntl.flock(alive, fcntl.LOCK_SH)
    if os.getppid() != parent:
        return
    if kind == "policy":
        from scenarios.serve import serve
        serve(*args)
    else:
        simulator(*args)


def records(run, run_id):
    """The files of one trial, written through to the disk, with their fingerprints."""
    out = {}
    for d, x in RECORDS:
        p = run / d / f"{run_id}.{x}"
        if p.exists():
            with open(p, "rb") as f:
                os.fsync(f.fileno())
            out[d] = file_sha(p)
    return out


def take(run, jobs, memory):
    """Next job with its start entry, or None at the end. Under the gate: once `stop` is set, no start entry can appear."""
    while not memory.stop.is_set() and os.getppid() == memory.parent:
        try:
            job = jobs.get(timeout=1)
        except queue.Empty:
            continue
        with memory.gate:
            now = time.time()
            if job is None or memory.stop.is_set() or now > memory.deadline:
                return None
            append(run / "started.jsonl", dict(run_id=job["run_id"], session=memory.session, time=now, pid=os.getpid()))
            return job


def simulator(run, pipe, jobs, done, memory):
    try:
        import torch
        torch.set_num_threads(1)
        from scenarios.background import BackgroundRunner
        from scenarios.serve import RemotePolicy
        r = BackgroundRunner(None, device="cpu")
        r.policy = RemotePolicy(pipe, memory)
        done.put(("ready", r.env.inner.shape_meta))
        while True:
            job = take(run, jobs, memory)
            if job is None:
                return
            done.put(("start", job["run_id"]))
            row, _, fatal = r.trial(run, job["run_id"], job["condition"], job["values"], job["env_seed"], job["policy_seed"], memory)
            row = dict(row, kind=job["kind"], trial=job["trial"], records=records(run, job["run_id"]), time=time.time())
            append(run / "results.jsonl", row)
            done.put(("row", row["run_id"], row["invalid_reason"] or "invalid" if fatal else ""))
            if fatal:
                return
    except BaseException:
        done.put(("crash", traceback.format_exc()[-1500:]))


# ---------------------------------------------------------------- parent
class Pool:
    def __init__(self, run, checkpoint, workers, monitor, session):
        ctx = mp.get_context("spawn")
        self.running = {}
        self.run_dir, self.monitor, self.stop, self.gate, self.peak = run, monitor, Flag(ctx), ctx.Lock(), ctx.RawValue("i", 0)
        STOPS.append(self.stop)
        self.jobs, self.done, pipes = ctx.Queue(), ctx.Queue(), [ctx.Pipe() for _ in range(workers)]
        memory = Memory(self.stop, self.gate, self.peak, os.getpid(), monitor.cap_mib, session, monitor.deadline)
        self.p = [ctx.Process(target=child, args=("policy", os.getpid(), str(checkpoint), [x for x, _ in pipes], self.done, memory))]
        self.p += [ctx.Process(target=child, args=("simulator", os.getpid(), run, y, self.jobs, self.done, memory)) for _, y in pipes]
        try:
            for p in self.p:
                p.start()
            for x, y in pipes:
                x.close()
                y.close()
            first = [self.get(600) for _ in self.p]
            self.policy = next(m[1] for m in first if m[0] == "policy")
            if any(m[1] != self.policy["shape_meta"] for m in first if m[0] == "ready"):
                raise RuntimeError("simulator and policy expect different observations")
        except BaseException:
            self.close(failed=True)
            raise

    def kill(self, processes):
        processes = [p for p in processes if p.pid is not None and p.is_alive()]
        for p in processes:
            p.kill()
        end = time.time() + 20
        for p in processes:
            p.join(max(0.1, end - time.time()))
            if p.is_alive():
                print(f"process {p.pid} does not end", flush=True)  # it holds the children's lock, so no other campaign can start

    def halt(self):
        """All trials end at their next check. After this call no start entry can appear: whoever was inside the gate has left it."""
        self.stop.set()
        if self.gate.acquire(timeout=10):
            self.gate.release()
        else:  # a process was killed inside the gate
            self.kill(self.p[1:])

    def get(self, limit_s):
        """Next message. Caps, a dead child and silence for too long all end the campaign."""
        end = time.time() + limit_s
        while True:
            self.peak.value = self.monitor.peak_mib
            self.monitor.check()
            if self.running and time.time() - min(self.running.values()) > SLOT_LIMIT_S:
                raise RuntimeError(f"a slot runs longer than {SLOT_LIMIT_S} s: {min(self.running, key=self.running.get)}")
            alive = all(p.is_alive() for p in self.p)
            if not alive:
                self.halt()
            try:
                m = self.done.get(timeout=1)
            except Exception:
                if not alive:
                    raise RuntimeError("a child process died")
                if time.time() > end:
                    raise RuntimeError(f"no progress for {limit_s} s")
                continue
            if m[0] == "crash":
                raise RuntimeError(m[1])
            if m[0] == "start":
                self.running[m[1]] = time.time()
                continue
            if m[0] == "row":
                self.running.pop(m[1], None)
                if not alive and not m[2]:
                    raise RuntimeError("a child process died")
            return m

    def run(self, jobs):
        finished = {r["run_id"] for r in lines(self.run_dir / "results.jsonl")}
        todo = [j for j in jobs if j["run_id"] not in finished]
        for j in todo[:len(self.p) - 1]:
            self.jobs.put(j)
        waiting = iter(todo[len(self.p) - 1:])  # one more for every finished trial
        for i in range(len(todo)):
            _, run_id, fatal = self.get(SLOT_LIMIT_S)
            if (i + 1) % 20 == 0 or i + 1 == len(todo):
                print(time.strftime("%H:%M:%S"), f"{i + 1}/{len(todo)}", f"peak {self.monitor.peak_mib} MiB", flush=True)
            if fatal:
                raise RuntimeError(f"stopped at {run_id}: {fatal}")
            for j in [next(waiting, None)]:
                if j:
                    self.jobs.put(j)

    def close(self, failed=False):
        """Normal end: the simulators finish. Failure: a running slot ends at its next check and writes its row. Then nothing may survive."""
        before = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGTERM)}  # it is ending already; the monitor still enforces the caps
        try:
            try:
                self.end(failed)
            finally:
                self.kill(self.p)
                self.jobs.cancel_join_thread()
        finally:
            for s, h in before.items():
                signal.signal(s, h)

    def end(self, failed):
        if failed:
            self.halt()
        self.p = [p for p in self.p if p.pid is not None]  # only what was started
        for _ in self.p:
            self.jobs.put(None)
        end = time.time() + 90
        for p in self.p[1:]:
            p.join(max(0.1, end - time.time()))
        self.stop.set()
        for p in self.p[:1]:
            p.join(max(5, end - time.time()))


def settle(run, now):
    """Before a session: a killed session is charged up to its last sign of life, half-written lines go, slots without a result become invalid."""
    for f in ("budget.jsonl", "sessions.jsonl", "started.jsonl", "results.jsonl"):
        if (run / f).exists():
            with open(run / f, "rb+") as x:
                cut_torn_line(x)
    charged = {r.get("start") for r in lines(run / "budget.jsonl")}
    sessions = lines(run / "sessions.jsonl")
    for s in sessions:
        if s["start"] not in charged:
            last = (run / "vram.csv").stat().st_mtime if (run / "vram.csv").exists() else 0  # written every 5 s while the session lives
            last = min(max(s["start"], last) + 60, now, *[x["start"] for x in sessions if x["start"] > s["start"]])  # later sessions are charged on their own
            append(run / "budget.jsonl", dict(stage="killed session", start=s["start"], end=last, gpu_s=last - s["start"]))
    jobs = {s["run_id"]: s for c in json.loads((run / "plan.json").read_text())["conditions"] for s in slots(c, 0, 10**6)}
    finished = {r["run_id"] for r in lines(run / "results.jsonl")}
    for s in lines(run / "started.jsonl"):
        if s["run_id"] not in finished:
            append(run / "results.jsonl", dict(jobs[s["run_id"]], status="TECH_INVALID", invalid_reason="started and never finished", time=time.time()))
            finished.add(s["run_id"])


def interleave(groups):
    """Trial 0 of every condition, then trial 1, ...: a drift of the machine cannot hit one condition only."""
    return [g[i] for i in range(max(map(len, groups), default=0)) for g in groups if i < len(g)]


def comparisons(run, pool, plan):
    """Single items, more trials for those on HOLD, AI scenarios."""
    single, ai = ([c for c in plan if c["kind"] == k] for k in ("single", "scenario"))
    pool.run(interleave([slots(c, 0, FIRST) for c in single]))
    if not (run / "more.json").exists():  # decided once, from the first 20 trials only
        write(run / "more.json", dict(conditions=judge.undecided(judge.load(run), plan)))
    more = json.loads((run / "more.json").read_text())["conditions"]
    if more != judge.undecided(judge.load(run), plan):
        raise RuntimeError("the stored list of extended conditions does not follow from the first trials")
    print("more trials for", more, flush=True)
    pool.run(interleave([slots(c, FIRST, FULL) for c in single if c["name"] in more]))
    pool.run(interleave([slots(c, 0, FIRST) for c in ai]))


def execute(a):
    from vcycle.run import T0, Occupied, sources, verify_checkpoint
    run, l = a.run, json.loads((a.run / "LOCK.json").read_text())
    if l["files"] != files(run) or l["sources"] != json.loads(json.dumps(sources())) or l["workers"] != a.workers or l["carried_gpu_s"] != lines(run / "budget.jsonl")[0]["gpu_s"]:
        raise SystemExit("code, plan, sources, number of workers or carried budget differ from the lock")
    verify_checkpoint(a.checkpoint, l["checkpoint_sha256"])
    plan = json.loads((run / "plan.json").read_text())["conditions"]

    def terminated(*_):
        """Stop by the user, or by the monitor when a cap is reached: told to all simulators at once."""
        for stop in STOPS:
            stop.set()
        raise SystemExit("terminated")

    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, terminated)
    orphans = open(CHILDREN, "a")
    try:
        fcntl.flock(orphans, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("child processes of another campaign are still running")
    with open(run / ".session.lock", "w") as mine:
        fcntl.flock(mine, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settle(run, T0)
        with Occupied(run, "execute") as monitor:
            append(run / "sessions.jsonl", dict(start=T0, pid=os.getpid()))
            fcntl.flock(orphans, fcntl.LOCK_SH)  # kept until this process ends; the children hold it too
            pool, ok = Pool(run, a.checkpoint, a.workers, monitor, T0), False
            try:
                append(run / "policies.jsonl", dict(start=T0, **{k: v for k, v in pool.policy.items() if k != "shape_meta"}))
                if any(pool.policy[k] != l[k] for k in ("checkpoint_sha256", "model_state_sha256", "config_sha256")):
                    raise RuntimeError("the policy process loaded other weights than locked")
                print("ready", a.workers, "simulators", flush=True)
                pool.run(slots(plan[0], 0, NORMAL))
                normal = judge.count(judge.load(run), "normal")
                print("normal", normal, flush=True)
                ended = "all stages" if judge.supports(normal, NORMAL) else "normal condition below its limits"
                if ended == "all stages":
                    comparisons(run, pool, plan)
                ok = True
            finally:
                pool.close(failed=not ok)
            if any(q.is_alive() for q in pool.p):
                raise RuntimeError("a child process does not end")
            monitor.check()
        # here all processes have ended, no cap was reached and the time is charged
        write(run / "complete.json", dict(session=T0, ended=ended))
        judge.main(run)
        print("finished:", ended, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("plan", "lock", "execute"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--suite", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--carry-s", type=float, required="plan" in sys.argv, help="GPU seconds already spent by earlier runs")
    p.add_argument("--seed", type=int, required="plan" in sys.argv, help="first seed; at least 10000 away from every other run in the same folder")
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    dict(plan=plan, lock=lock, execute=execute)[a.command](a)
