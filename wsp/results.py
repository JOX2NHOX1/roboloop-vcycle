"""Tables of stage 2, by the rules locked before the first edit.

  python -m wsp.results dev                     all registered dev runs next to the original policy on the same starts, and the chosen candidate
  python -m wsp.results exam RUN                repaired, kept, lost; recomputed from the trial records, not read from a stored table
"""
import fcntl
import json
import sys
from pathlib import Path

import scenarios.judge as J
import scenarios.run as R
from scenarios.run import lines, write

from wsp.campaign import SET_HERE, DEV, HOME, MAIN1, configure, fixed, registry, same_plan, sha, spent, used, ended, empty_starts, CAP_S, EXAM_S

OLD = json.loads((MAIN1 / "verdicts.json").read_text())
CHECKED = set()
WAS = {k: v["verdict"] for k, v in OLD["items"].items()}


def dev_rows():
    """Every registered dev run with its counts."""
    before = [getattr(m, k) for m, k in SET_HERE]
    try:
        configure("dev")  # the rule in the lock of a dev run is the one of a dev run
        return _dev_rows()
    finally:
        for (m, k), v in zip(SET_HERE, before):
            setattr(m, k, v)


def _dev_rows():
    out = []
    for r in registry():
        f = HOME / "runs" / r["run"] / "dev.json"
        if not f.exists() and ended(f.parent):  # all trials are there, only the counting was interrupted
            J.main(f.parent)
        d = json.loads(f.read_text()) if f.exists() else dict(final=False, counts={})
        if d["final"]:  # counted again from the trial records
            seen = (str(f.parent), sha(f.parent / "results.jsonl"), sha(f.parent / "LOCK.json"))
            if seen not in CHECKED:  # reads every image and video; once per program is enough
                J.evidence(f.parent)
                CHECKED.add(seen)
            rows = J.load(f.parent)
            if not ended(f.parent) or d["counts"] != {c: dict(zip(("success", "valid", "invalid"), J.count(rows, c))) for c in ("normal",) + DEV}:
                raise SystemExit(f"{r['run']}: the stored counts do not follow from the trial records")
        lock = json.loads((HOME / "runs" / r["run"] / "LOCK.json").read_text()) if d["final"] else {}
        if d["final"] and lock["checkpoint_sha256"] != r["checkpoint_sha256"]:
            raise SystemExit(f"{r['run']} ran with another copy than registered")
        n = {c: x["success"] for c, x in d["counts"].items()}
        out.append(dict(r, final=d["final"], n=n, invalid=sum(x["invalid"] for x in d["counts"].values()), invalid_normal=d["counts"].get("normal", dict(invalid=0))["invalid"], four=sum(n.get(c, 0) for c in DEV)))
    return out


def choose():
    """Normal at least 8 of 10, then the largest sum over the four failed conditions, then the smaller change."""
    able = [r for r in dev_rows() if r["role"] == "candidate" and r["final"] and r["n"]["normal"] >= 8]
    return min(able, key=lambda r: (-r["four"], r["relative_change"]), default=None)


def controls(best):
    """As good: at least the same sum over the four conditions, with a normal result that the selection rule would accept. An invalid trial of a control
    counts as a success here, one of the edit as none, so that no missing trial can make the edit look better."""
    return {r["role"]: dict(run=r["run"], normal=r["n"]["normal"], four=r["four"], invalid_normal=r["invalid_normal"], invalid_four=r["invalid"] - r["invalid_normal"], edit_four=best["four"], edit_invalid=best["invalid"],
                            as_good_as_the_edit=r["four"] + r["invalid"] - r["invalid_normal"] >= best["four"] and r["n"]["normal"] + r["invalid_normal"] >= 8) for r in dev_rows() if best and r["final"] and r["control_of"] == best["edit_sha256"]}


def dev():
    base = {(r["condition"], r["trial"]): r["status"] for r in lines(MAIN1 / "results.jsonl")}
    n = {c: sum(base[c, t] == "SUCCESS" for t in range(10)) for c in ("normal",) + DEV}
    print(f"{'':28}{'role':>10}{'change':>8}{'normal':>7}" + "".join(f"{c.split('=')[0]:>18}" for c in DEV) + "   sum of four")
    for r in [dict(run="original policy (main1)", role="-", relative_change=0, final=True, n=n, invalid=0, four=sum(n[c] for c in DEV))] + dev_rows():
        print(f"{r['run']:28}{r['role']:>10}{r['relative_change']:>8.4f}" + (f"{r['n']['normal']:>7}" + "".join(f"{r['n'][c]:>18}" for c in DEV) + f"{r['four']:>10}" if r["final"] else "   not complete") + (f"   {r['invalid']} invalid" if r["invalid"] else ""))
    best = choose()
    print("chosen by the rule:", best["run"] if best else "none")
    for k, x in controls(best).items():
        print(f"its {k} control: {x['four']} against {best['four']} of 40, normal {x['normal']} against {best['n']['normal']}, invalid {x['invalid_four'] + x['invalid_normal']} against {best['invalid']};", "the control is as good: the edit must not be called meaningful" if x["as_good_as_the_edit"] else "the edit is better")
    for r in dev_rows():
        if not r["final"]:
            print(r["run"], "did not reach its end and takes no part in the selection")


def exam(run):
    run = Path(run)
    started = json.loads((HOME / "EXAM_STARTED.json").read_text())
    if started["run"] != run.name or started["fixed"] != fixed() or sha(run / "LOCK.json") != started["lock_sha256"] or sha(run / "plan.json") != started["plan_sha256"] or any(sha(HOME / "runs" / k / "results.jsonl") != v for k, v in started["dev"].items()):
        raise SystemExit("not the registered exam, or code, rules, stage 1 data or policy changed since its start")
    if not lines(run / "started.jsonl"):  # so no table, and no run of the original policy, exists while the exam may still begin
        raise SystemExit("no trial of the exam has begun: start it again, there is nothing to judge")
    with open(run / ".session.lock") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)  # refuses while the exam runs
        same_plan(run)
        configure("exam")
        J.evidence(run)
        s, why = J.summary(run), J.interruptions(run)
        if not (run / "verdicts.json").exists():  # the program was stopped before the table; `why` says whether the exam itself is complete
            write(run / "verdicts.json", dict(final=not why, interruptions=why, **s))
        stored = json.loads((run / "verdicts.json").read_text())
    if stored != json.loads(json.dumps(dict(final=not why, interruptions=why, **s))) or set(s["conditions"]) != set(OLD["conditions"]):
        raise SystemExit("the stored verdicts do not follow from the trial records")
    n, now, c = s["normal"], {k: x["verdict"] for k, x in s["items"].items()}, s["conditions"]
    kept_normal = n["success"] >= 48  # of the 60 planned; an invalid trial is no success
    group = lambda a, b: [k for k in WAS if (WAS[k], now[k]) == (a, b)]
    lost = [k for k in WAS if WAS[k] != "FAIL" and now[k] == "FAIL"]
    open_ = [k for k, x in c.items() if x["verdict"] == "NOT JUDGED" or x["invalid_trials_matter"]]
    open_items = {c[k]["item"] for k in open_ if c[k]["kind"] == "single"}
    repaired, seconds, total = [k for k in group("FAIL", "PASS") if k not in open_items], used(run), spent()
    in_budget = seconds <= EXAM_S and total <= CAP_S
    ok = bool(not why and kept_normal and repaired and not lost and not open_items and in_budget)
    out = dict(final=not why, normal=f"{n['success']}/{n['planned']}", normal_invalid=n["invalid"], normal_kept=kept_normal, repaired=repaired, pass_but_open=[k for k in group("FAIL", "PASS") if k in open_items], better_not_confirmed=group("FAIL", "HOLD"), still_fail=group("FAIL", "FAIL"),
               lost=lost, pass_not_confirmed=group("PASS", "HOLD"), pass_kept=group("PASS", "PASS"), hold_to_pass=group("HOLD", "PASS"), hold_kept=group("HOLD", "HOLD"), not_judged_or_open_because_of_invalid_trials=open_,
               ai_scenarios_worse=[k for k, x in c.items() if x["kind"] == "scenario" and x["verdict"] == "FAIL" != OLD["conditions"][k]["verdict"]], success=ok, all_four_repaired=ok and len(repaired) == 4,
               starts_without_a_trial=len(empty_starts(run)), gpu_s=f"{seconds:.2f}", gpu_s_total=f"{total:.2f}", in_budget=in_budget, controls_on_old_seeds=controls(next(r for r in dev_rows() if r["run"] == started["candidate"])), dev_not_finished=started["dev_not_finished"])
    for k, x in c.items():
        o = OLD["conditions"][k]
        print(f"{k:34} {o['success']:>2}/{o['valid']:<2} {o['verdict']:5} -> {x['success']:>2}/{x['valid']:<2} {x['verdict']}{'   invalid ' + str(x['invalid']) if x['invalid'] else ''}")
    print("Out of valid trials in this table; the summary counts normal out of the 60 planned.")
    print(json.dumps(out, indent=1))
    write(run / "stage2.json", out)


if __name__ == "__main__":
    dev() if sys.argv[1] == "dev" else exam(sys.argv[2])
