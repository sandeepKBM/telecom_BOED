#!/usr/bin/env python
"""[telecom_boed] v2 of scripts/guess_eval.py (that script is immutable). EVALUATION code. Machine-written output.

    python -I scripts/guess_eval_v2.py RUN_DIR [RUN_DIR ...] [--out-md OUT.md] [--out-json OUT.json] [--order start|end]

Fixes vs v1 (user-approved 2026-11-30):
 1. Guess columns cover EVERY episode that has a sidecar group: learn/match_v2.match_by_input_v2 pairs the episodes v1 dropped (identical
    agent-visible inputs) with the unused sidecar groups by trial seed, then run order (see that module). Every guess metric is shown
    with (matched m / total n); `pairing` says how many pairs were unique / seed-pinned / order-tiebroken.
 2. Incomplete runs are flagged in the row: `n=119/160 INCOMPLETE rc=124` (eval/completeness.py; rc 124 or fewer episodes than planned).
 3. unknown tool = tau2's own unknown-tool error only: `Error: Tool '<name>' not found.` (tau2/environment/toolkit.py:141); customer-lookup
    "... not found" errors are no longer counted.
Everything else (Brier, MAE, set match, parse rate) is v1's code, imported unchanged.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "scripts"))

import guess_eval as v1  # noqa: E402
from telecom_boed.eval import metrics  # noqa: E402
from telecom_boed.eval.completeness import run_completeness  # noqa: E402
from telecom_boed.learn.match_v2 import match_v2  # noqa: E402

UNKNOWN_TOOL_RE = re.compile(r"^\s*Error: Tool '[^']*' not found\.\s*$")  # tau2/environment/toolkit.py:141 (+ environment.py "Error: " prefix)
MAX_TURN_COLS = v1.MAX_TURN_COLS
_mean = v1._mean
_f = v1._f


def tool_validity(sim: dict) -> tuple[int, int, int]:
    """(agent tool calls, calls whose tool message has no error, tau2 unknown-tool errors)."""
    msgs = sim.get("messages") or []
    res = {m.get("id"): m for m in msgs if m.get("role") == "tool" and m.get("requestor") == "assistant"}
    calls = ok = unknown = 0
    for i in metrics.agent_turn_indices(msgs):
        for tc in msgs[i].get("tool_calls") or []:
            calls += 1
            r = res.get(tc.get("id"))
            if r is None:
                continue
            if not r.get("error"):
                ok += 1
            elif UNKNOWN_TOOL_RE.match(str(r.get("content") or "")):
                unknown += 1
    return calls, ok, unknown


def evaluate(run_dir: Path | str, order: str = "start") -> dict:
    run = metrics.load_run(run_dir)
    sims = run["results"].get("simulations", [])
    match, minfo = match_v2(sims, run["sidecar"], order)
    comp = run_completeness(run_dir)
    ends: Counter = Counter()
    rewards, calls, ok_calls, unknown = [], 0, 0, 0
    per_turn: dict[int, list] = defaultdict(list)
    per_turn_f: dict[int, list] = defaultdict(list)
    last_b, last_bf, last_mae, mae_all, sm_last = [], [], [], [], []
    parsed = turns = has_field = only = 0
    for s in sims:
        term = s.get("termination_reason")
        term = getattr(term, "value", term)
        msgs = s.get("messages") or []
        ends[metrics.end_class(term, metrics._last_user_text(msgs))] += 1
        rewards.append(1.0 if (s.get("reward_info") or {}).get("reward") == 1.0 else 0.0)
        c, o, u = tool_validity(s)
        calls, ok_calls, unknown = calls + c, ok_calls + o, unknown + u
        recs = match.get(s["id"])
        if not recs:
            continue
        e = v1.episode_guess_stats(s.get("task_id", ""), recs)
        turns += e["turns"]
        parsed += sum(e["parsed"])
        has_field += e["has_field"]
        only += e["guess_only"]
        for t, (b, bf) in enumerate(zip(e["brier"], e["brier_filter"]), start=1):
            per_turn[t].append(b)
            per_turn_f[t].append(bf)
        last_b.append(e["brier"][-1])
        last_bf.append(e["brier_filter"][-1])
        last_mae.append(e["mae"][-1])
        mae_all += e["mae"]
        if e["set_match_last"] is not None:
            sm_last.append(1.0 if e["set_match_last"] else 0.0)
    n = len(sims)
    return {
        "arm": Path(run_dir).name, "path": str(run_dir), "n": n, "matched": len(match), "planned": comp["planned"], "rc": comp["rc"],
        "incomplete": comp["incomplete"], "row_label": comp["label"],
        "pairing": {k: minfo[k] for k in ("n_unique", "n_seed", "n_order")}, "order": order, "unmatched_sim_ids": minfo["unmatched"],
        "pass": _mean(rewards), "endings": dict(sorted(ends.items())),
        "tool_calls": calls, "valid_tool_rate": (ok_calls / calls) if calls else None, "unknown_tool_calls": unknown,
        "guess_field_turns": has_field, "turns_matched": turns, "guess_parse_rate": (parsed / has_field) if has_field else None,
        "guess_only_turns": only,
        "brier_by_turn": [{"turn": t, "n": len([x for x in v if x is not None]), "guess": _mean(v), "filter": _mean(per_turn_f[t])}
                          for t, v in sorted(per_turn.items())],
        "brier_last": _mean(last_b), "brier_filter_last": _mean(last_bf),
        "mae_vs_filter": _mean(mae_all), "mae_vs_filter_last": _mean(last_mae),
        "set_match_last": _mean(sm_last), "set_match_last_n": len(sm_last),
    }


def render_md(arms: list[dict]) -> str:
    out = ["# guess_eval_v2 (machine-written by scripts/guess_eval_v2.py)", "",
           "Guess columns: value (matched m/total n episodes). `rows` = episodes in results.json / planned; INCOMPLETE = tau2 rc 124 or fewer than planned.", "",
           "| arm | rows | matched m/n | pairing unique/seed/order | pass | valid tool | unknown tool | guess parse | guess-only | Brier last | filter Brier last | MAE vs filter | MAE last | set match@0.5 last (parsed k; m/n) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        mn = f"{a['matched']}/{a['n']}"
        p = a["pairing"]
        out.append(f"| {a['arm']} | {a['row_label']} | {mn} | {p['n_unique']}/{p['n_seed']}/{p['n_order']} | {_f(a['pass'])} | "
                   f"{_f(a['valid_tool_rate'])} ({a['tool_calls']}) | {a['unknown_tool_calls']} | {_f(a['guess_parse_rate'])} | {a['guess_only_turns']} | "
                   f"{_f(a['brier_last'], 4)} ({mn}) | {_f(a['brier_filter_last'], 4)} ({mn}) | {_f(a['mae_vs_filter'], 4)} ({mn}) | "
                   f"{_f(a['mae_vs_filter_last'], 4)} ({mn}) | {_f(a['set_match_last'])} (k={a['set_match_last_n']}; {mn}) |")
    out += ["", "## endings", "", "| arm | endings |", "|---|---|"]
    out += [f"| {a['arm']} | {', '.join(f'{k}={v}' for k, v in a['endings'].items())} |" for a in arms]
    out += ["", f"## Brier by turn index (guess / filter; first {MAX_TURN_COLS} turns; n = matched episodes with a parsed guess)", ""]
    for a in arms:
        row = " ".join(f"t{b['turn']}:{_f(b['guess'], 4)}/{_f(b['filter'], 4)}(n={b['n']})" for b in a["brier_by_turn"][:MAX_TURN_COLS])
        out.append(f"- {a['arm']}: {row}")
    out += ["", f"Pairing order: sims by start_time vs sidecar groups by first record position, within trial-seed class (order={arms[0]['order'] if arms else 'start'})."]
    return "\n".join(out) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out-md")
    ap.add_argument("--out-json")
    ap.add_argument("--order", choices=("start", "end"), default="start")
    a = ap.parse_args(argv)
    arms = [evaluate(d, a.order) for d in a.run_dirs]
    md = render_md(arms)
    if a.out_md:
        Path(a.out_md).write_text(md)
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(arms, indent=1) + "\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
