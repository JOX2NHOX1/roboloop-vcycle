"""Verdicts per condition and per ODD item. The rule was fixed before any run.

  python -m scenarios.judge RUN_DIR

Trial i has the same seeds in every condition. The interval treats the samples as independent; when equal starts make results more alike,
as expected, it is wider than needed: fewer wrong FAILs, more HOLDs.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .odd import Odd

LIMIT_PERCENT, Z = 20, 1.6448536269514722  # tolerated drop of the success rate; 90 % two-sided interval
HORIZON = 500  # controls after which a trial without success has failed
MIN_NORMAL = 0.4  # below this success rate of the normal condition a drop cannot be judged
MIN_VALID = 0.8  # at least this share of the planned trials must be valid, otherwise there is no verdict


def wilson(k, n):
    p, d = k / n, 1 + Z * Z / n
    c, h = (p + Z * Z / 2 / n) / d, Z * math.sqrt(p * (1 - p) / n + Z * Z / 4 / n / n) / d
    return c - h, c + h


def drop(normal, cond):
    """Normal success rate minus the condition's, with the Newcombe interval for two independent samples. Each argument is (successes, valid trials)."""
    (a, n), (b, m) = normal, cond
    d, (l1, u1), (l2, u2) = a / n - b / m, wilson(a, n), wilson(b, m)
    return d, d - math.sqrt((a / n - l1) ** 2 + (u2 - b / m) ** 2), d + math.sqrt((u1 - a / n) ** 2 + (b / m - l2) ** 2)


def verdict(normal, cond):
    """PASS: the whole interval is below 20 points. FAIL: the drop is above 20 points and the interval excludes 0. HOLD: neither."""
    (a, n), (b, m) = normal, cond
    d = drop(normal, cond)
    more_than_limit = 100 * (a * m - b * n) > LIMIT_PERCENT * n * m  # whole numbers: exactly 20 points is not "more than"
    return "PASS" if d[2] < LIMIT_PERCENT / 100 else "FAIL" if more_than_limit and d[1] > 0 else "HOLD", d


def load(run):
    """Result rows, checked one by one against the plan: right seeds and values, no unknown and no repeated slot."""
    from .run import lines, slots
    run, rows = Path(run), []
    plan = {s["run_id"]: s for c in json.loads((run / "plan.json").read_text())["conditions"] for s in slots(c, 0, 10**6)}
    for r in lines(run / "results.jsonl"):
        want = plan.pop(r["run_id"], None)
        if want is None or any(r[k] != want[k] for k in ("condition", "kind", "trial", "values", "env_seed", "policy_seed")) or r["status"] not in ("SUCCESS", "TASK_FAIL", "TECH_INVALID"):
            raise ValueError(f"row {r['run_id']} is repeated, unknown or differs from the plan")
        rows.append(r)
    return rows


def contents(run, row, chunks):
    """The record files can be read and say what the row says: every image, the applied background, one policy answer per chunk."""
    import imageio
    import numpy as np
    name, frames = row["run_id"], row["actual_controls"] + 1
    try:
        z = np.load(run / "frames" / f"{name}.npz")
        arrays = {k: z[k] for k in z.files}  # reads everything, with the checksums of the archive
        back = json.loads((run / "readbacks" / f"{name}.json").read_text())
        timing = json.loads((run / "timing" / f"{name}.json").read_text())
        decoded = sum(1 for _ in imageio.v2.get_reader(str(run / "videos" / f"{name}.mp4")).iter_data())
    except Exception as e:
        raise ValueError(f"{name}: a record cannot be read: {type(e).__name__}")
    checks = back["checks"]
    planned = {k: x for k, x in row["values"].items() if x is not None and k not in ("nut_slip_mm", "hand_push_N")}  # those two happen during the trial and are in the row
    applied = all(abs(c["measured"] - c["requested"]) <= c["tol"] for c in checks.values()) and all(k in checks and checks[k]["requested"] == x for k, x in planned.items())
    if not applied or back["problems"] or back["background"] != row["values"] or back["env_seed"] != row["env_seed"]:
        raise ValueError(f"{name}: the measured background is not the planned one")
    if not decoded == len(arrays["wrist_raw_u8"]) == len(arrays["external_raw_u8"]) == frames or not len(timing["inference_s"]) == len(arrays["policy_actions10"]) == chunks:
        raise ValueError(f"{name}: number of images or policy answers")


def evidence(run):
    """The plan, code, rule and policy are the locked ones, and every valid row has its start entry, a complete trace with the same end, and its files."""
    from . import run as r
    run = Path(run)
    lock, started = json.loads((run / "LOCK.json").read_text()), defaultdict(list)
    for s in r.lines(run / "started.jsonl"):
        started[s["run_id"]].append(s["session"])
    if lock["files"] != r.files(run) or lock["rule"] != r.rule():
        raise ValueError("plan, code or rule differ from the lock")
    policies, sessions = r.lines(run / "policies.jsonl"), Counter(s["start"] for s in r.lines(run / "sessions.jsonl"))
    if any(p[k] != lock[k] for p in policies for k in ("checkpoint_sha256", "model_state_sha256", "config_sha256")):
        raise ValueError("a session loaded another policy than the locked one")
    policies, valid = Counter(p["start"] for p in policies), []
    for row in load(run):
        name = row["run_id"]
        if len(started[name]) != 1:
            raise ValueError(f"{name}: not started exactly once")
        if row["status"] == "TECH_INVALID":
            continue
        if sessions[started[name][0]] != 1 or policies[started[name][0]] != 1:
            raise ValueError(f"{name}: its session is not recorded exactly once with its policy")
        for d, x in r.RECORDS:
            f = run / d / f"{name}.{x}"
            if not f.exists() or r.file_sha(f) != row["records"].get(d):
                raise ValueError(f"{name}: {d} is missing or changed")
        *steps, end = map(json.loads, (run / "trace" / f"{name}.jsonl").read_text().splitlines())
        steps, n, won = [s for s in steps if "control" in s], row["actual_controls"], row["status"] == "SUCCESS"
        if (end["terminal"], end["controls"], end["frames"], end["env_seed"], end["policy_seed"]) != (row["status"], n, n + 1, row["env_seed"], row["policy_seed"]):
            raise ValueError(f"{name}: row and trace differ")
        if [s["control"] for s in steps] != list(range(1, n + 1)) or [s["oracle_success"] for s in steps] != [False] * (n - 1) + [won] or not won and n != HORIZON:
            raise ValueError(f"{name}: the trace is incomplete or its success check does not fit the row")
        valid.append((run, row, end["chunks"]))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda x: contents(*x), valid))


def count(rows, condition, first=None):
    """(successes, valid, invalid) of a condition, or of its first trials only."""
    c = Counter(r["status"] for r in rows if r["condition"] == condition and (first is None or r["trial"] < first))
    return c["SUCCESS"], c["SUCCESS"] + c["TASK_FAIL"], c["TECH_INVALID"]


def supports(normal, planned):
    """Whether the normal condition allows any verdict: complete, valid enough, successful enough."""
    k, n, bad = normal
    return n + bad == planned and n >= MIN_VALID * planned and k >= MIN_NORMAL * n


def undecided(rows, plan):
    """Single items on HOLD after their first trials: they get the rest of their trials."""
    normal, out = count(rows, "normal"), []
    for c in plan:
        if c["kind"] == "single":
            k, n, bad = count(rows, c["name"], c["first"])
            if n + bad != c["first"]:
                raise ValueError(f"{c['name']}: the first {c['first']} trials are not complete")
            if n >= MIN_VALID * c["first"] and verdict(normal[:2], (k, n))[0] == "HOLD":
                out.append(c["name"])
    return out


def cut_off(row):
    """Invalid for another reason than the check of the background before the first control. Then the outcome may have mattered."""
    return row["status"] == "TECH_INVALID" and not (row.get("actual_controls") == 0 and row["invalid_reason"].startswith("TechInvalid: ") and "wall-clock" not in row["invalid_reason"])


def with_invalid(rows, c, more):
    """Every verdict that could have come out, for every possible number of successes among the invalid trials."""
    (a, n, x), (k1, m1, x1), (k, m, x2), out = count(rows, "normal"), count(rows, c["name"], c["first"]), count(rows, c["name"]), set()
    for normal in ((a + i, n + x) for i in range(x + 1)):
        if not supports((*normal, 0), n + x):
            out.add("NOT JUDGED")
            continue
        for won in range(x1 + 1):
            v = verdict(normal, (k1 + won, m1 + x1))[0]
            if c["kind"] != "single" or v != "HOLD":
                out.add(v)
            elif c["name"] not in more:  # it would have got the rest of its trials
                out.add("UNKNOWN, the other trials were not run")
            else:
                out |= {verdict(normal, (k + won + later, m + x2))[0] for later in range(x2 - x1 + 1)}
    return out


def summary(run):
    run, odd = Path(run), Odd()
    rows, plan = load(run), json.loads((run / "plan.json").read_text())["conditions"]
    more = json.loads((run / "more.json").read_text())["conditions"] if (run / "more.json").exists() else []
    if (run / "more.json").exists() and more != undecided(rows, plan):
        raise ValueError("the list of extended conditions does not follow from the first trials")
    trials = {c["name"]: {r["trial"] for r in rows if r["condition"] == c["name"]} for c in plan}
    if any(max(t, default=-1) >= (c["first"] if c["name"] not in more else len(c["trials"])) for c in plan for t in [trials[c["name"]]]):
        raise ValueError("a trial was run that the plan does not allow at this point")
    normal, planned = count(rows, "normal"), {c["name"]: c["first"] if c["name"] not in more else len(c["trials"]) for c in plan}
    ready = supports(normal, planned["normal"])
    out = dict(normal=dict(success=normal[0], valid=normal[1], invalid=normal[2], planned=planned["normal"]), conditions={}, items={})
    for c in plan[1:]:
        name, n = c["name"], planned[c["name"]]
        k, valid, bad = count(rows, name)
        v, d, extremes = "NOT JUDGED", (None,) * 3, set()
        reason = "normal condition incomplete or below its limits" if not ready else "trials missing" if valid + bad != n else "too few valid trials" if valid < MIN_VALID * n else ""
        if not reason:
            v, d = verdict(normal[:2], (k, valid))
            if v == "HOLD" and c["kind"] == "single" and not (run / "more.json").exists():
                reason = "more trials to come"
        if valid + bad == n and normal[1] + normal[2] == planned["normal"] and bad + normal[2]:
            extremes = with_invalid(rows, c, more)
            if extremes - {v} and any(cut_off(r) for r in rows if r["condition"] in ("normal", name)):
                v, d, reason = "NOT JUDGED", (None,) * 3, reason or "a trial was cut off and its outcome could change the verdict"
        events = Counter(e for r in rows if r["condition"] == name and r["status"] != "TECH_INVALID" for e in (r.get("event") or {}).values())
        out["conditions"][name] = dict(kind=c["kind"], item=c.get("item"), title=c.get("title"), success=k, valid=valid, invalid=bad, planned=n, drop=d[0], low=d[1], high=d[2], verdict=v, reason=reason, invalid_trials_matter=bool(extremes - {v}), verdicts_with_invalid_trials=sorted(extremes), events=dict(events))
    for n, i in odd.items.items():
        v = {c["verdict"] for c in out["conditions"].values() if c["item"] == n}
        out["items"][n] = dict(layer=i.layer, label=i.label, verdict=next(x for x in ("FAIL", "NOT JUDGED", "HOLD", "PASS") if x in v))
    return out


def interruptions(run):
    """Why the verdicts of this run are not final; empty if it ran from start to end in one session.

    A stop, cap or crash cuts off long trials more often than short ones, so it can favour successes.
    """
    from .run import lines, slots
    run = Path(run)
    sessions, done = [s["start"] for s in lines(run / "sessions.jsonl")], json.loads((run / "complete.json").read_text()) if (run / "complete.json").exists() else {}
    why = [] if len(sessions) == 1 else [f"{len(sessions)} sessions instead of one"]
    charged = [b for b in lines(run / "budget.jsonl") if "start" in b]
    if not done or [done["session"]] != sessions[-1:] or [(b["stage"], b["start"], b["error"]) for b in charged if b["stage"] == "execute"] != [("execute", done["session"], "")] or len(charged) != 1:
        return why + ["it did not run to its end"]
    plan, more = json.loads((run / "plan.json").read_text())["conditions"], json.loads((run / "more.json").read_text())["conditions"] if (run / "more.json").exists() else None
    if done["ended"] == "all stages" and more is not None:
        want = [s["run_id"] for c in plan for s in slots(c, 0, 10**6 if c["name"] in more else c["first"])]
    else:
        want = [s["run_id"] for s in slots(plan[0], 0, 10**6)]
        if done["ended"] == "all stages" or supports(count(load(run), "normal"), plan[0]["first"]):
            why.append("stages are missing")
    if not sorted(want) == sorted(r["run_id"] for r in load(run)) == sorted(s["run_id"] for s in lines(run / "started.jsonl")):
        why.append("the trials are not exactly those of the plan")
    return why


def main(run):
    evidence(run)
    s = summary(run)
    why = interruptions(run)
    s = dict(final=not why, interruptions=why, **s)
    print("FINAL: one uninterrupted session" if not why else f"PROVISIONAL, not to be used as the result: {'; '.join(why)}")
    print("normal", s["normal"])
    for n, c in s["conditions"].items():
        interval = f"drop {c['drop']:+.2f} [{c['low']:+.2f}, {c['high']:+.2f}]" if c["drop"] is not None else ""
        print(f"{c['verdict']:10} {n:34} {c['success']:>2}/{c['valid']:<2} of {c['planned']} invalid {c['invalid']}{' (could be ' + '/'.join(c['verdicts_with_invalid_trials']) + ')' if c['invalid_trials_matter'] else ''} {interval} {c['events'] or ''} {c['reason']}")
    print({n: i["verdict"] for n, i in s["items"].items()})
    from .run import write
    write(Path(run) / "verdicts.json", s)


if __name__ == "__main__":
    main(sys.argv[1])
