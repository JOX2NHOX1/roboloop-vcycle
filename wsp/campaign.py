"""Closed-loop tests of an edited copy of the policy with the unchanged program of stage 1 (scenarios/).

  python -m wsp.campaign dev  NAME ROLE COPY.ckpt     ROLE: candidate, random or reversed. Normal and the four failed end values, trials 0-9, old seeds
  python -m wsp.campaign exam NAME COPY.ckpt          everything, new seeds, once, verdicts against the ORIGINAL normal result
  python -m wsp.campaign base NAME ORIGINAL.ckpt      only the normal condition with the new seeds, original policy, after the exam

Nothing of scenarios/ or vcycle/ is changed; the number of trials (dev) and the reference of the verdict (exam) are set from here.
Before a run starts this program checks the GPU budget of its stage, and that the copy is a registered, checked edit;
for the exam also that the copy is the one the selection rule gives and that the plan is the plan of main1 with other seeds.
"""
import fcntl
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import scenarios.judge as J
import scenarios.run as R
from wsp import paths

HOME = paths.ONE
SUITE, MAIN1 = paths.SUITE, paths.MAIN1
ORIGINAL_SHA = json.loads((MAIN1 / "LOCK.json").read_text())["checkpoint_sha256"]
ORIGINAL_NORMAL = (53, 60)  # main1, the policy before any edit
SEED = dict(dev=2026122400, exam=2026300000, base=2026300000)
DEV, DEV_TRIALS, MAX_CANDIDATES = ("table_brightness=0.5", "other_nut_mm=130", "light=0.4", "wrist_gain=0.6"), 10, 4
CARRIED_S, CAP_S, EXAM_S, DEV_S, DEV_RUN_S = 13611.0, 21600, 5300, 2300, 420  # GPU seconds: spent before stage 2, cap, kept for the exam, all dev runs, one dev run
own_verdict, own_rule, own_interruptions = J.verdict, R.rule, J.interruptions
MIN_MEMORY_GB = 32  # 12 simulators, the policy and this program need about 30; other work beside them once stopped a run
MIN_CELLS = 3  # below this the controls can come out equal to the edit or to each other; edit.py compares the three for every control
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def used(run):
    """GPU seconds of a run; a session that was killed before it was charged counts up to its last sign of life."""
    b = [x for x in R.lines(run / "budget.jsonl") if "start" in x]
    lost = [s["start"] for s in R.lines(run / "sessions.jsonl") if s["start"] not in {x["start"] for x in b}]
    return sum(x["gpu_s"] for x in b) + sum(max(60, (run / "vram.csv").stat().st_mtime + 60 - s if (run / "vram.csv").exists() else 0) for s in lost)


def spent():
    """Everything used so far, over all runs of stage 2."""
    return CARRIED_S + sum(used(f.parent) for f in HOME.glob("runs/*/budget.jsonl"))


def registry():
    return R.lines(HOME / "registry.jsonl")


def fixed():
    """Fingerprints of what the result rests on besides the locked files of stage 1."""
    here = Path(__file__).parent
    return {**{f"wsp/{f.name}": sha(f) for f in sorted(here.glob("*.py"))}, **{f"main1/{f}": sha(MAIN1 / f) for f in ("plan.json", "results.jsonl", "verdicts.json", "LOCK.json")}}


def dev_counts(run):
    """End of a dev run: evidence as in stage 1, then counts only. An invalid trial counts as no success and is shown."""
    J.evidence(run)
    rows, why = J.load(run), J.interruptions(run)
    out = {c: dict(zip(("success", "valid", "invalid"), J.count(rows, c))) for c in ("normal",) + DEV}
    R.write(Path(run) / "dev.json", dict(final=ended(Path(run)), interruptions=why, counts=out))
    print("dev", "FINAL" if ended(Path(run)) else "NOT COMPLETE", why, out)


STOPPED = ("the campaign was stopped", "time cap reached", "GPU memory over cap", "memory monitor", "terminated by signal", "the policy process is gone", "never finished")  # how a trial ends when the whole run stops


def ended(run):
    """A dev run whose 50 trials all came to their own end, even if the program was stopped while it closed: it counts and is not repeated.
    A trial that is invalid by itself has ended; one that was cut off because the whole run stopped has not."""
    rows = R.lines(run / "results.jsonl")
    cut = [r for r in rows if r["status"] == "TECH_INVALID" and any(x in r["invalid_reason"] for x in STOPPED)]
    return len(rows) == DEV_TRIALS * (1 + len(DEV)) and not cut


def empty_starts(run):
    """Sessions that ended before any trial began. They cannot have favoured anything."""
    used_ = {s["session"] for s in R.lines(run / "started.jsonl")}
    return [s["start"] for s in R.lines(run / "sessions.jsonl") if s["start"] not in used_]


def interruptions(run):
    """The check of stage 1, looking at the sessions in which trials began. Empty starts stay charged and are named in the result."""
    run, empty = Path(run), empty_starts(Path(run))
    if not empty or len(empty) == len(R.lines(run / "sessions.jsonl")):
        return own_interruptions(run)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        for f in ("plan.json", "more.json", "complete.json", "results.jsonl", "started.jsonl"):
            if (run / f).exists():
                (t / f).symlink_to((run / f).resolve())
        for f in ("sessions.jsonl", "budget.jsonl"):
            (t / f).write_text("".join(json.dumps(x) + "\n" for x in R.lines(run / f) if x.get("start") not in empty))
        return own_interruptions(t)


SET_HERE = ((R, "NORMAL"), (R, "FIRST"), (R, "FULL"), (R, "rule"), (J, "MIN_NORMAL"), (J, "MIN_VALID"), (J, "undecided"), (J, "main"), (J, "verdict"), (J, "interruptions"))
STAGE1 = [getattr(m, k) for m, k in SET_HERE]


def configure(kind):
    """The settings of one kind of run. Always from the values of stage 1, whatever was set before."""
    for (m, k), v in zip(SET_HERE, STAGE1):
        setattr(m, k, v)
    J.interruptions = interruptions
    if kind == "dev":
        R.NORMAL = R.FIRST = R.FULL = DEV_TRIALS
        J.MIN_NORMAL, J.MIN_VALID = 0.0, 0.01  # a dev run gives counts, no verdicts
        J.undecided = lambda rows, plan: []
        J.main = dev_counts
    else:
        J.verdict = lambda normal, cond: own_verdict(ORIGINAL_NORMAL, cond)
        R.rule = lambda: dict(own_rule(), verdict_against=list(ORIGINAL_NORMAL))
    if kind == "base":
        J.MIN_NORMAL = 1.01  # ends after the normal condition


def same_plan(run):
    a, b = (json.loads((r / "plan.json").read_text())["conditions"] for r in (MAIN1, run))
    if [dict(c, seed=0) for c in a] != [dict(c, seed=0) for c in b] or {c["seed"] for c in b} != {SEED["exam"]}:
        raise SystemExit("the plan is not the plan of main1 with the new seeds")


def limit(seconds):
    """The monitor ends the run at this many GPU seconds, also in the middle of a trial."""
    import vcycle.run as V
    own = V.Occupied
    V.Occupied = lambda run, stage: own(run, stage, seconds)


def recheck(checkpoint, info):
    """The copy differs from the original only in the tensors its note names."""
    from wsp import ckpt
    from wsp.edit import ORIGINAL
    if sha(ORIGINAL) != ORIGINAL_SHA or json.loads(json.dumps(ckpt.changed(ORIGINAL, checkpoint))) != info["per_tensor"]:
        raise SystemExit("the copy differs from the original in another way than its note says")


def idle():
    """Nothing else of this project runs: the two locks of stage 1 are free. Nobody can take them before execute() does, because every start of stage 2 holds .campaign.lock."""
    for p in ("/tmp/roboloop_vcycle_gpu.lock", R.CHILDREN):
        with open(p, "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("another run is active")


def once(path, obj):
    """The file appears complete or not at all, and only if it did not exist."""
    part = Path(f"{path}.part")
    R.write(part, obj)
    try:
        os.link(part, path)
    finally:
        part.unlink()


def make(kind, run, checkpoint):
    a = SimpleNamespace(run=run, suite=SUITE, checkpoint=Path(checkpoint), workers=12, seed=SEED[kind], carry_s=spent())
    glob = Path.glob
    Path.glob = lambda self, pattern: iter(()) if pattern == "*/plan.json" else glob(self, pattern)  # seeds are controlled here, not by the folder
    try:
        R.plan(a)
    finally:
        Path.glob = glob
    if kind == "dev":
        p = json.loads((run / "plan.json").read_text())
        p["conditions"] = [dict(c, first=DEV_TRIALS, trials=c["trials"][:DEV_TRIALS]) for c in p["conditions"] if c["kind"] == "normal" or c["name"] in DEV]
        (run / "plan.json").write_text(json.dumps(p, ensure_ascii=False, indent=1) + "\n")
    else:
        same_plan(run)
    R.lock(a)
    return a


def main():
    with open(HOME / ".campaign.lock", "a") as f:  # one start at a time, held until the run ends
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another start of stage 2 is active")
        start()


def start():
    kind, name, role, checkpoint = sys.argv[1], sys.argv[2], sys.argv[3] if sys.argv[1] == "dev" else None, sys.argv[-1]
    run, prints, digest = HOME / "runs" / name, fixed(), sha(checkpoint)
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise SystemExit("a run name has small letters, digits and _ only")
    free = next(int(x.split()[1]) for x in open("/proc/meminfo") if x.startswith("MemAvailable")) / 2**20
    if free < MIN_MEMORY_GB:
        raise SystemExit(f"only {free:.0f} GB of memory free")
    exam = HOME / "EXAM_STARTED.json"
    if kind == "exam" and exam.exists() and not R.lines(run / "started.jsonl"):  # marked, but no trial began: the same locked exam may still begin
        m = json.loads(exam.read_text())
        if any((run / f).exists() for f in ("verdicts.json", "stage2.json")) or any(json.loads(p.read_text())["conditions"][0]["seed"] == SEED["exam"] and p.parent != run and (p.parent / "sessions.jsonl").exists() for p in HOME.glob("runs/*/plan.json")):
            raise SystemExit("a table exists, or the new seeds were used by another run: the exam cannot begin again")
        if (m["run"], m["checkpoint_sha256"], m["fixed"]) == (name, digest, prints) and (m["lock_sha256"], m["plan_sha256"]) == (sha(run / "LOCK.json"), sha(run / "plan.json")):
            configure(kind)
            limit(EXAM_S - used(run))
            return R.execute(SimpleNamespace(run=run, checkpoint=Path(checkpoint), workers=12))
    if kind not in SEED or run.exists():  # a failed start leaves its folder; the next one gets another name
        raise SystemExit("unknown kind, or this run exists: no run is repeated")
    info = json.loads(Path(checkpoint + ".json").read_text()) if kind != "base" else None
    if kind == "base" and digest != ORIGINAL_SHA or info and (info["checkpoint_sha256"] != digest or digest == ORIGINAL_SHA or not info["values_changed"]):
        raise SystemExit("not the original policy" if kind == "base" else "the copy has no matching check, or changes nothing")
    left = CAP_S - R.CLEANUP_S - spent()
    dev_s = sum(used(HOME / "runs" / r["run"]) for r in registry())
    share = left - EXAM_S if role == "random" else min(DEV_S - dev_s, left - EXAM_S)  # addendum 2: the random control may go beyond the share of the dev runs, never into the exam's
    if left < dict(dev=EXAM_S + DEV_RUN_S, exam=4900, base=450)[kind] or kind == "dev" and share < DEV_RUN_S:
        raise SystemExit(f"only {left:.0f} GPU seconds left, {dev_s:.0f} used by dev runs: not enough for this stage")
    if exam.exists() != (kind == "base"):
        raise SystemExit("the exam has started: no more edits, no second exam" if exam.exists() else "the new seeds stay unused until the exam is over")
    if kind == "base":
        done = HOME / "runs" / json.loads(exam.read_text())["run"] / "stage2.json"  # written by results.py after the check of the evidence
        if not done.exists() or any(json.loads(p.read_text())["conditions"][0]["seed"] == SEED["base"] and p.parent != done.parent and (p.parent / "sessions.jsonl").exists() for p in HOME.glob("runs/*/plan.json")):
            raise SystemExit("the exam is not over and judged, or the original policy had its run already")
    chosen, tested = None, []
    if kind == "dev":
        old = registry()
        if role not in ("candidate", "random", "reversed") or role != (info["control"] or "candidate") or role != "candidate" and info["control_of"] not in {r["edit_sha256"] for r in old if r["role"] == "candidate"}:
            raise SystemExit("the role does not fit the edit, or it is the control of no tested candidate")
        if role == "candidate" and info["values_changed"] < MIN_CELLS:
            raise SystemExit("too few changed cells for meaningful controls")
        before = [r["run"] for r in old if r["checkpoint_sha256"] == digest]  # addendum 1: a run that did not reach its end is replaced once, as a whole
        if len(before) > 1 or before and ended(HOME / "runs" / before[0]) or not before and role == "candidate" and len({r["checkpoint_sha256"] for r in old if r["role"] == "candidate"}) >= MAX_CANDIDATES:
            raise SystemExit("four candidates were tested already, or this copy was")
    if kind == "exam":
        from wsp.results import choose, dev_rows
        chosen, tested = choose(), dev_rows()
        if not chosen or chosen["checkpoint_sha256"] != digest:
            raise SystemExit(f"the selection rule gives {chosen and chosen['run']}, not this copy")
        waiting = [r["run"] for r in tested if not r["final"] and sum(x["checkpoint_sha256"] == r["checkpoint_sha256"] for x in tested) == 1]
        if waiting and left >= EXAM_S + DEV_RUN_S and dev_s + DEV_RUN_S <= DEV_S:  # a stopped random control is needed in any case, see below
            raise SystemExit(f"stopped runs still to be repeated: {waiting}")
        controls = {r["role"] for r in tested if r["final"] and r["control_of"] == chosen["edit_sha256"]}
        if "random" not in controls or "reversed" not in controls and left >= EXAM_S + DEV_RUN_S and dev_s + DEV_RUN_S <= DEV_S:
            raise SystemExit(f"controls of this candidate still to be tested; done: {sorted(controls)}")
    if kind != "base":
        recheck(checkpoint, info)
    configure(kind)
    a = make(kind, run, checkpoint)
    locked = json.loads((run / "LOCK.json").read_text())
    if locked["checkpoint_sha256"] != digest:
        raise SystemExit("the copy changed while it was locked")
    if kind == "dev":
        R.append(HOME / "registry.jsonl", dict(run=name, role=role, replaces=(before or [None])[0], control_of=info["control_of"], checkpoint_sha256=digest, edit_sha256=info["edit_sha256"], relative_change=info["relative_change"], time=time.time()))
    if kind == "exam":
        idle()
        once(exam, dict(  # the exam exists once, whatever becomes of it
                       run=name, candidate=chosen["run"], checkpoint_sha256=digest, lock_sha256=sha(run / "LOCK.json"), plan_sha256=sha(run / "plan.json"), fixed=prints,
                           dev={r["run"]: sha(HOME / "runs" / r["run"] / "results.jsonl") for r in registry() if (HOME / "runs" / r["run"] / "results.jsonl").exists()}, dev_not_finished=[r["run"] for r in tested if not r["final"]], time=time.strftime("%F %T %z"), spent_s=spent()))
    limit(dict(dev=share, exam=EXAM_S, base=450)[kind])  # the shares of the rules hold during the run too
    R.execute(a)


if __name__ == "__main__":
    main()
