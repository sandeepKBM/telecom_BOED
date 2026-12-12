"""[telecom_boed] S6 step 0: why the scripted teacher fails, per intent and per fault (CPU only, machine-written).

Reads teacher run dirs (results.json + sidecar.jsonl), joins each episode to its sidecar records (build_sft.match_all) and reports per intent:
pass rate, termination reasons, the decision phase of the last logged turn, the final belief (p_repaired, degenerate, faults the
filter missed or invented at P >= 0.5), the expected user actions that never happened (reward_info.action_checks with action_match
false), and the most common teacher action sequences of failed vs passed episodes. Per fault: pass rate of the episodes that contain it.

CLI: python scripts/teacher_failure_report.py RUN_DIR [RUN_DIR ...] --out-md OUT.md --out-json OUT.json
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

BELIEF_THR = 0.5        # a fault counts as "believed" at marginal >= this
FIXED_THR = 0.9         # p_repaired >= this at the end = the teacher thought the phone was fixed
TOP_N = 8


def _chosen_label(rec: dict) -> Optional[str]:
    """Short label of the action a sidecar record chose: request_device:tool1+tool2, agent_tool:name, transfer, claim, ask, or phase/step."""
    d = rec.get("decision") or {}
    ch = d.get("chosen")
    if isinstance(ch, dict):
        tools = [a.get("tool") or a.get("name") for a in ch.get("actions") or [] if isinstance(a, dict)]
        kind = ch.get("kind") or "?"
        return f"{kind}:{'+'.join(t for t in tools if t)}" if tools else kind
    if d.get("phase"):
        return f"{d['phase']}:{d.get('step') or ''}".rstrip(":")
    return None


def _final_belief(recs: list[dict]) -> Optional[dict]:
    for r in reversed(recs):
        b = (r.get("parse") or {}).get("belief") or {}
        if b.get("fault_marginals"):
            return b
    return None


def _last_phase(recs: list[dict]) -> Optional[str]:
    for r in reversed(recs):
        ph = (r.get("decision") or {}).get("phase")
        if ph:
            return ph
    return None


def _missed_actions(sim: dict) -> list[str]:
    out = []
    for a in (sim.get("reward_info") or {}).get("action_checks") or []:
        if not a.get("action_match"):
            act = a.get("action") or {}
            args = act.get("arguments") or {}
            out.append(act.get("name", "?") + (json.dumps(args, sort_keys=True) if args else ""))
    return out


def episode_record(sim: dict, task: Optional[dict], recs: list[dict]) -> dict:
    ep = metrics.analyze_episode(sim, task)
    true = set(ep["faults"])
    b = _final_belief(recs)
    fm = (b or {}).get("fault_marginals") or {}
    believed = {f for f, p in fm.items() if float(p) >= BELIEF_THR}
    labels = [x for x in (_chosen_label(r) for r in recs) if x]
    return {
        "task_id": ep["task_id"], "trial": ep["trial"], "intent": ep["intent"], "faults": sorted(true), "persona": ep["persona"],
        "success": ep["success"], "termination": ep["termination"], "turns": ep["turns"], "n_sidecar": len(recs),
        "last_phase": _last_phase(recs),
        "p_repaired": None if b is None else b.get("p_repaired"),
        "degenerate": None if b is None else bool(b.get("degenerate")),
        "belief_missed": sorted(true - believed) if b is not None else None,
        "belief_invented": sorted(believed - true) if b is not None else None,
        "missed_actions": _missed_actions(sim),
        "actions": labels,
    }


def collect(run_dirs: list[str]) -> list[dict]:
    eps = []
    for rd in run_dirs:
        run = metrics.load_run(rd)
        sims = run["results"].get("simulations") or []
        matches, _ = match_all(sims, run["sidecar"])
        for s in sims:
            rec = episode_record(s, run["tasks"].get(s.get("task_id")), matches.get(s.get("id"), []))
            rec["run"] = run["name"]
            eps.append(rec)
    return eps


def _seq(actions: list[str]) -> str:
    """Action sequence with consecutive repeats collapsed (x3)."""
    out: list[str] = []
    for a in actions:
        if out and out[-1].split(" x")[0] == a:
            base, _, n = out[-1].partition(" x")
            out[-1] = f"{base} x{int(n or 1) + 1}"
        else:
            out.append(a)
    return " > ".join(out)


def summarize(eps: list[dict]) -> dict:
    by_intent: dict[str, list[dict]] = defaultdict(list)
    for e in eps:
        by_intent[e["intent"]].append(e)
    intents = {}
    for intent, es in sorted(by_intent.items()):
        fail = [e for e in es if not e["success"]]
        fail_b = [e for e in fail if e["p_repaired"] is not None]
        intents[intent] = {
            "n": len(es), "passed": sum(e["success"] for e in es),
            "pass_rate": round(sum(e["success"] for e in es) / len(es), 4) if es else None,
            "termination_failed": dict(Counter(e["termination"] for e in fail).most_common()),
            "last_phase_failed": dict(Counter(e["last_phase"] for e in fail).most_common()),
            "failed_with_belief": len(fail_b),
            "failed_believed_fixed": sum(1 for e in fail_b if (e["p_repaired"] or 0) >= FIXED_THR),
            "failed_degenerate": sum(1 for e in fail_b if e["degenerate"]),
            "failed_belief_missed_any": sum(1 for e in fail_b if e["belief_missed"]),
            "belief_missed_faults_failed": dict(Counter(f for e in fail_b for f in e["belief_missed"]).most_common(TOP_N)),
            "belief_invented_faults_failed": dict(Counter(f for e in fail_b for f in e["belief_invented"]).most_common(TOP_N)),
            "missed_actions_failed": dict(Counter(a for e in fail for a in e["missed_actions"]).most_common(TOP_N)),
            "last3_failed": dict(Counter(" > ".join(e["actions"][-3:]) for e in fail).most_common(TOP_N)),
            "seq_failed": dict(Counter(_seq(e["actions"]) for e in fail).most_common(5)),
            "seq_passed": dict(Counter(_seq(e["actions"]) for e in es if e["success"]).most_common(5)),
        }
    per_fault: dict[str, list[bool]] = defaultdict(list)
    for e in eps:
        for f in e["faults"]:
            per_fault[f"{e['intent']}/{f}"].append(e["success"])
    faults = {k: {"n": len(v), "pass_rate": round(sum(v) / len(v), 4)} for k, v in sorted(per_fault.items())}
    return {"n_episodes": len(eps), "intents": intents, "per_fault": faults,
            "thresholds": {"belief": BELIEF_THR, "fixed": FIXED_THR}}


def _kv(d: dict) -> str:
    return "; ".join(f"`{k}` {v}" for k, v in d.items()) or "-"


def render_md(summary: dict, run_dirs: list[str]) -> str:
    L = ["# teacher_failure_report (machine-written by scripts/teacher_failure_report.py; do not hand-edit)", "",
         "Runs: " + ", ".join(f"`{r}`" for r in run_dirs), "",
         f"Episodes: {summary['n_episodes']}. Believed fault = final marginal >= {BELIEF_THR}; believed fixed = final p_repaired >= "
         f"{FIXED_THR}.", "",
         "| intent | n | passed | pass rate | failed with belief | failed, believed fixed | failed, degenerate | failed, belief missed a fault |",
         "|---|---|---|---|---|---|---|---|"]
    for k, v in summary["intents"].items():
        L.append(f"| {k} | {v['n']} | {v['passed']} | {v['pass_rate']} | {v['failed_with_belief']} | {v['failed_believed_fixed']} | "
                 f"{v['failed_degenerate']} | {v['failed_belief_missed_any']} |")
    for k, v in summary["intents"].items():
        L += ["", f"## {k}", "",
              f"- termination (failed): {_kv(v['termination_failed'])}",
              f"- last phase (failed): {_kv(v['last_phase_failed'])}",
              f"- faults the final belief missed (failed): {_kv(v['belief_missed_faults_failed'])}",
              f"- faults the final belief invented (failed): {_kv(v['belief_invented_faults_failed'])}",
              f"- expected user actions never done (failed): {_kv(v['missed_actions_failed'])}",
              f"- last 3 teacher actions (failed): {_kv(v['last3_failed'])}",
              f"- top sequences (failed): {_kv(v['seq_failed'])}",
              f"- top sequences (passed): {_kv(v['seq_passed'])}"]
    L += ["", "## pass rate per fault (episodes containing the fault)", "", "| intent/fault | n | pass rate |", "|---|---|---|"]
    for k, v in summary["per_fault"].items():
        L.append(f"| {k} | {v['n']} | {v['pass_rate']} |")
    return "\n".join(L) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args(argv)
    eps = collect(a.runs)
    summary = summarize(eps)
    Path(a.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_md).write_text(render_md(summary, a.runs))
    Path(a.out_json).write_text(json.dumps({"summary": summary, "episodes": eps}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
