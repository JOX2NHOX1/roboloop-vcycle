"""AI agent proposes scenarios inside the ODD, code accepts or rejects them, Scenic draws the numbers.

  python -m scenarios.generate --out suite_dir      (Python with Scenic 3; the claude command line for the proposal)

The agent returns data only: which items change, over which values, and why. It writes no code, sees no result and does not judge.
Its text never enters the Scenic program, because a Scenic program is executable Python. Nothing it proposes is repaired.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path

import yaml

from .odd import UNSET, Odd, OddError

COUNT, ASK, TRIALS, SEED = 8, 10, 20, 20261224
NAME, TEXT = re.compile(r"^[a-z][a-z0-9_]{2,40}$"), ("title", "situation", "hypothesis")
SYSTEM = """You design test scenarios for a robot skill, following the V-model: scenarios are derived from an operational design \
domain (ODD), executed, and judged by independent code.
The trained policy with its arm, gripper and controller is the EGO. It is fixed. You never change it and never describe a fault inside it.
Your scenarios change only the BACKGROUND the ego works in. The ODD is a fixed skeleton of six layers for that background. You supply \
the content: concrete situations that could plausibly occur in a workshop and are informative about where the ego breaks.
Rules:
- Use only item names from the ODD, inside their ranges. Items you omit keep their normal value.
- Each scenario is one coherent real situation with one cause or chain of causes, not a random mixture. Every scenario changes at least \
two layers, because each item is already tested alone. The situation text must explain every changed item.
- Together the scenarios must use all six layers, each layer at least twice, and as many different items as possible.
- Vary severity. Do not put everything at the extreme: a test everyone fails teaches nothing.
- Give each item exactly one of fixed, range, options. Prefer ranges.
- hypothesis states what you expect to happen and why, so that the run can contradict it.
- title, situation and hypothesis are in Korean, short and plain."""


def schema(odd):
    num, text = {"type": "number"}, {"type": "string"}
    choice = {"type": "object", "additionalProperties": False, "properties": {
        "fixed": num, "range": {"type": "array", "items": num, "minItems": 2, "maxItems": 2}, "options": {"type": "array", "items": num, "minItems": 1, "maxItems": 8}}}
    one = {"type": "object", "additionalProperties": False, "required": ["name", *TEXT, "items"], "properties": {
        "name": {"type": "string", "description": "snake_case identifier"}, **{f: text for f in TEXT},
        "items": {"type": "object", "additionalProperties": False, "properties": {n: choice for n in odd.items}}}}
    return {"type": "object", "additionalProperties": False, "required": ["scenarios"], "properties": {"scenarios": {"type": "array", "minItems": ASK, "maxItems": ASK, "items": one}}}


def ask_claude(prompt, odd, model="opus"):
    """One call through the Claude Code command line: no tools, no project files, no saved session."""
    cmd = ["claude", "-p", "--model", model, "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
           "--output-format", "json", "--max-budget-usd", "2", "--system-prompt", SYSTEM, "--json-schema", json.dumps(schema(odd))]
    with tempfile.TemporaryDirectory() as empty:
        out = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=empty, timeout=600)
    reply = json.loads(out.stdout) if out.returncode == 0 else {}
    if reply.get("is_error") or reply.get("structured_output") is None:
        raise SystemExit(f"the agent returned no structured output: {(out.stderr or out.stdout)[-500:]}")
    return reply["structured_output"], sorted(reply.get("modelUsage", {}))


def values_of(item, spec):
    """The checked values, or the two ends of the range, of one proposed item."""
    if len(spec) != 1:
        raise OddError(f"{item.name}: give exactly one of fixed, range, options")
    (kind, v), = spec.items()
    v = [v] if kind == "fixed" else list(v)
    if kind not in ("fixed", "range", "options") or not v or (kind == "range" and not (len(v) == 2 and v[0] < v[1])):
        raise OddError(f"{item.name}: malformed {kind}")
    return [item.check(x) for x in v]


def check(odd, reply):
    """Accepted scenarios and rejected ones with the reason."""
    accepted, rejected = [], []
    for s in reply["scenarios"]:
        try:
            if not all(isinstance(s[k], str) and s[k].strip() for k in ("name", *TEXT)) or not isinstance(s["items"], dict):
                raise OddError("name, title, situation, hypothesis and items are required")
            if not NAME.match(str(s["name"])) or s["name"] in [a["name"] for a in accepted]:
                raise OddError("name must be unique snake_case")
            ends = {n: values_of(odd.items[n], spec) for n, spec in s["items"].items() if n in odd.items or odd.complete({n: 0})}
            always = {odd.items[n].layer for n, v in ends.items() if odd.items[n].default in UNSET or not min(v) <= odd.items[n].default <= max(v)}
            if len(always) < 2:
                raise OddError("fewer than two layers always change")
        except (OddError, KeyError, TypeError) as e:
            rejected.append(dict(name=str(s.get("name")) if isinstance(s, dict) else None, reason=f"{type(e).__name__}: {e}"))
            continue
        accepted.append({k: s[k] for k in ("name", *TEXT, "items")})
    return accepted, rejected


def to_scenic(odd, items):
    """Program text from ODD names and checked numbers only."""
    lines = [f"# ODD {odd.sha256[:16]}; generated, do not edit"]
    for n, spec in items.items():
        (kind, _), = spec.items()
        v = [repr(x) for x in values_of(odd.items[n], spec)]
        lines.append(f"param {n} = " + (v[0] if kind == "fixed" else f"{'Range' if kind == 'range' else 'Uniform'}({', '.join(v)})"))
    return "\n".join(lines) + "\n"


def sample(odd, scenario):
    import numpy
    import scenic
    code = to_scenic(odd, scenario["items"])
    own = int.from_bytes(hashlib.sha256(f"{SEED}|{scenario['name']}".encode()).digest()[:4], "big")
    random.seed(own)
    numpy.random.seed(own)
    compiled, trials = scenic.scenarioFromString(code), []
    for _ in range(TRIALS):
        params = compiled.generate(maxIterations=100)[0].params
        trials.append({n: float(params[n]) for n in scenario["items"]})
    check_trials(odd, scenario, trials)
    return code, trials


def check_trials(odd, scenario, trials):
    """Second check, independent of Scenic: every draw is what the agent proposed and inside the ODD."""
    if len(trials) != TRIALS:
        raise OddError(f"{scenario['name']}: {len(trials)} trials")
    for t in trials:
        odd.complete(t)
        if set(t) != set(scenario["items"]):
            raise OddError(f"{scenario['name']}: other items than proposed")
        for n, spec in scenario["items"].items():
            v = values_of(odd.items[n], spec)
            if not (v[0] <= t[n] <= v[1] if "range" in spec else t[n] in v):
                raise OddError(f"{scenario['name']}: {n}={t[n]} was not proposed")


def check_suite(odd, folder):
    """The suite is the first accepted scenarios of the stored reply, with valid draws. Returns it."""
    folder = Path(folder)
    suite, stored = (json.loads((folder / f).read_text()) for f in ("suite.json", "agent_reply.json"))
    accepted, _ = check(odd, stored["reply"])
    if suite["odd_sha256"] != odd.sha256 or [{k: v for k, v in s.items() if k != "trials"} for s in suite["scenarios"]] != accepted[:COUNT] or len(accepted) < COUNT:
        raise OddError("the suite does not follow from the stored reply and this ODD")
    for s in suite["scenarios"]:
        check_trials(odd, s, s["trials"])
    return suite


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reply", type=Path, help="use a stored agent_reply.json instead of asking again")
    a = p.parse_args()
    out, odd = a.out, Odd()
    out.mkdir(parents=True)
    prompt = f"Propose {ASK} scenarios.\n\n# ODD\n" + yaml.safe_dump({k: odd.raw[k] for k in ("ego", "sensing", "native_variation", "layers")}, allow_unicode=True, sort_keys=False)
    stored = json.loads(a.reply.read_text()) if a.reply else None
    if stored and (stored["prompt"], stored["system"]) != (prompt, SYSTEM):
        raise SystemExit("the stored reply answers another prompt")
    reply, model = (stored["reply"], stored["model"]) if stored else ask_claude(prompt, odd)
    (out / "agent_reply.json").write_text(json.dumps(dict(model=model, system=SYSTEM, prompt=prompt, reply=reply), ensure_ascii=False, indent=1) + "\n")
    accepted, rejected = check(odd, reply)
    if len(accepted) < COUNT:
        raise SystemExit(f"only {len(accepted)} scenarios accepted: {rejected}")
    suite = []
    for s in accepted[:COUNT]:  # the first ones in the agent's order, nobody picks
        code, trials = sample(odd, s)
        (out / f"{s['name']}.scenic").write_text(code)
        suite.append(dict(s, trials=trials))
    (out / "suite.json").write_text(json.dumps(dict(odd_sha256=odd.sha256, agent_model=model, scenic_version=version("scenic"), seed=SEED, scenarios=suite,
                                                    not_used=[s["name"] for s in accepted[COUNT:]], rejected=rejected), ensure_ascii=False, indent=1) + "\n")
    check_suite(odd, out)
    for s in suite:
        print(s["name"], "|", s["title"], "|", json.dumps(s["items"]))
    print("rejected", rejected)


if __name__ == "__main__":
    main()
