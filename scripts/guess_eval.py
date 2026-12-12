#!/usr/bin/env python
"""[telecom_boed] S0 C8: per-arm eval table for boed-guess / teacher runs on dev20. EVALUATION code (reads the task id's fault set as truth).

    python -I scripts/guess_eval.py RUN_DIR [RUN_DIR ...] [--out-md OUT.md] [--out-json OUT.json]

RUN_DIR = one run folder with results.json + sidecar.jsonl (one arm). Episodes are joined to sidecar records with eval/metrics.match_sidecar
(match_sidecar, then learn/build_sft.relaxed_match for boed-script lookup records; unmatched episodes still count for pass / endings / tool validity, but not for the guess columns). Columns per arm:
  n, pass (reward 1), endings (metrics.end_class counts), valid tool calls = agent tool calls whose tool message has no error
  (and unknown = error "not found"), guess parse rate = sidecar parse.guess_ok over matched turns (boed-guess only), guess-only turns,
  Brier of the guess vs the TRUE initial faults (task id; mean over the 19 fault names, unlisted = 0) at each turn index (first 12) and at the
  last turn, Brier of the Bayes filter's own marginals (reference), mean |guess - filter marginal| (all turns, last turn),
  set match at 0.5 at the last turn (over episodes whose last guess parsed; also the count).
Machine-written; nothing typed by hand.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telecom_boed.eval import metrics  # noqa: E402
from telecom_boed.learn.build_sft import match_all  # noqa: E402
from telecom_boed.learn.guess import FAULT_NAMES, brier, mae_vs_filter, set_match, split_guess  # noqa: E402

MAX_TURN_COLS = 12


def _mean(xs: list) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def tool_validity(sim: dict) -> tuple[int, int, int]:
    """(agent tool calls, calls whose tool message has no error, unknown-tool errors)."""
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
            elif "not found" in str(r.get("content") or "").lower():
                unknown += 1
    return calls, ok, unknown


def episode_guess_stats(task_id: str, recs: list[dict]) -> dict:
    """Per-turn lists for one matched episode."""
    truth = metrics.parse_task_id(task_id)[1]
    guesses, fms, ok = [], [], []
    only = 0
    for r in recs:
        p = r.get("parse") or {}
        # review fix 2026-11-16: an unparsed guess on a guess-agent turn counts as the EMPTY guess (P=0 for every fault), so guess and
        # filter scores cover the same turns; None only when the record has no guess field at all (non-guess agents).
        if "raw_content" in p:  # re-parse offline with the current parser (same parser for every run, 2026-11-16)
            g, _ = split_guess(p.get("raw_content"))
            p = {**p, "guess": g, "guess_ok": g is not None}
        ok.append(bool(p.get("guess_ok")))
        guesses.append(p.get("guess") if p.get("guess_ok") else ({} if "guess_ok" in p else None))
        fms.append((p.get("belief") or {}).get("fault_marginals") or None)
        only += bool(p.get("guess_only"))
    n_has_field = sum(1 for p in (r.get("parse") or {} for r in recs) if "guess_ok" in p)
    return {"brier": [brier(g, truth) for g in guesses], "brier_filter": [brier(f, truth) if f else None for f in fms],
            "mae": [mae_vs_filter(g, f) for g, f in zip(guesses, fms)], "parsed": ok,
            "has_field": n_has_field, "guess_only": only,
            "set_match_last": set_match(guesses[-1], truth) if guesses else None, "turns": len(recs)}


def evaluate(run_dir: Path | str) -> dict:
    run = metrics.load_run(run_dir)
    sims = run["results"].get("simulations", [])
    match, _ = match_all(sims, run["sidecar"])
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
        last_user = metrics._last_user_text(msgs)
        ends[metrics.end_class(term, last_user)] += 1
        ri = s.get("reward_info") or {}
        rewards.append(1.0 if ri.get("reward") == 1.0 else 0.0)
        c, o, u = tool_validity(s)
        calls, ok_calls, unknown = calls + c, ok_calls + o, unknown + u
        recs = match.get(s["id"])
        if not recs:
            continue
        e = episode_guess_stats(s.get("task_id", ""), recs)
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
        "arm": Path(run_dir).name, "path": str(run_dir), "n": n, "matched": len(match),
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


def _f(x: Optional[float], nd: int = 3) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def render_md(arms: list[dict]) -> str:
    out = ["# guess_eval (machine-written by scripts/guess_eval.py)", ""]
    out += ["| arm | n | matched | pass | valid tool | unknown tool | guess parse | guess-only | Brier last | filter Brier last | MAE vs filter | MAE last | set match@0.5 last (n) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        out.append(f"| {a['arm']} | {a['n']} | {a['matched']} | {_f(a['pass'])} | {_f(a['valid_tool_rate'])} ({a['tool_calls']}) | "
                   f"{a['unknown_tool_calls']} | {_f(a['guess_parse_rate'])} | {a['guess_only_turns']} | {_f(a['brier_last'], 4)} | "
                   f"{_f(a['brier_filter_last'], 4)} | {_f(a['mae_vs_filter'], 4)} | {_f(a['mae_vs_filter_last'], 4)} | "
                   f"{_f(a['set_match_last'])} ({a['set_match_last_n']}) |")
    out += ["", "## endings", "", "| arm | endings |", "|---|---|"]
    out += [f"| {a['arm']} | {', '.join(f'{k}={v}' for k, v in a['endings'].items())} |" for a in arms]
    out += ["", f"## Brier by turn index (guess / filter; first {MAX_TURN_COLS} turns; n = episodes with a parsed guess)", ""]
    for a in arms:
        row = " ".join(f"t{b['turn']}:{_f(b['guess'], 4)}/{_f(b['filter'], 4)}(n={b['n']})" for b in a["brier_by_turn"][:MAX_TURN_COLS])
        out.append(f"- {a['arm']}: {row}")
    return "\n".join(out) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out-md")
    ap.add_argument("--out-json")
    a = ap.parse_args(argv)
    arms = [evaluate(d) for d in a.run_dirs]
    md = render_md(arms)
    if a.out_md:
        Path(a.out_md).write_text(md)
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(arms, indent=1) + "\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
