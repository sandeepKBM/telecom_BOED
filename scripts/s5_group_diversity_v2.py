#!/usr/bin/env python3
"""[telecom_boed] S5 GRPO within-group variety, v2 (s5_group_diversity.py is unchanged). v1 merged rows by task_id across steps and across a
discarded group and its replacement. v2 groups by (step, uid) and then by task_id inside the uid, because the dynamic-sampling refill REUSES the uid for the
replacement group (same uid, new task_id). Within one (step, uid): the sub-group with the LATEST t_end is the KEPT group (what the trainer used), earlier
sub-groups are DISCARDED (flat, replaced). Discarded and kept groups are reported in separate tables with separate summaries.
Needs dumps from agent loop tau2_telecom_v2 (rows carry uid, t_end, excluded; `step` is used when a row has it, else None: uids are fresh per step so
(None, uid) is still one step). Rows without uid (v1 dumps) fall back to one group per task_id and are listed under "legacy (no uid)" - not split into kept/discarded.
Excluded episodes (stream_error / eval_error) are counted per group and left out of the distinct/mixed statistics.
Flat kept groups (all equal rewards after refill rounds ran out) are reported as-is (mixed = no); this script does not decide how they are handled.
Usage: s5_group_diversity_v2.py RUN_DIR [RUN_DIR ...]"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s5_group_diversity import _first_diff, _key  # noqa: E402  (unchanged helpers of v1)


def load_rows(run_dir: str) -> list:
    files = sorted(glob.glob(os.path.join(run_dir, "episodes", "*.jsonl")) + glob.glob(os.path.join(run_dir, "episodes_*.jsonl")))
    return [json.loads(ln) for f in files for ln in open(f) if ln.strip()]


def split_groups(rows: list) -> list:
    """-> list of dicts {step, uid, task, rows, status in kept|discarded|legacy}. Pure (tested)."""
    by_uid: dict = {}
    legacy: dict = {}
    for r in rows:
        if r.get("uid") is None:
            legacy.setdefault(r["task_id"], []).append(r)
        else:
            by_uid.setdefault((r.get("step"), r["uid"]), {}).setdefault(r["task_id"], []).append(r)
    out = []
    for (step, uid), tasks in by_uid.items():
        order = sorted(tasks, key=lambda t: max(x.get("t_end", 0.0) for x in tasks[t]))
        for pos, t in enumerate(order):
            out.append({"step": step, "uid": uid, "task": t, "rows": tasks[t], "status": "kept" if pos == len(order) - 1 else "discarded"})
    for t, rs in legacy.items():
        out.append({"step": None, "uid": None, "task": t, "rows": rs, "status": "legacy"})
    return out


def stats(g: dict) -> dict:
    allrows = g["rows"]
    rows = [r for r in allrows if not r.get("excluded")]
    seqs = [[_key(m) for m in r.get("messages", [])] for r in rows]
    first, role = None, "-"
    for i in range(len(seqs)):
        for j in range(i + 1, len(seqs)):
            k = _first_diff(seqs[i], seqs[j])
            if k is not None and (first is None or k < first):
                first = k
                role = rows[i]["messages"][k].get("role") if k < len(rows[i]["messages"]) else "end"
    rew = [float(r["debug_score"]) if r.get("debug_reward") else float(r.get("reward", 0.0)) for r in rows]
    return {"step": g["step"], "uid": g["uid"], "task": g["task"], "status": g["status"], "n": len(allrows), "n_valid": len(rows),
            "excluded": len(allrows) - len(rows), "distinct": len({json.dumps(s) for s in seqs}), "first_diff": first, "first_diff_role": role,
            "rewards": rew, "mixed": len(set(rew)) > 1, "debug": any(r.get("debug_reward") for r in rows)}


def report(run_dir: str) -> list:
    return [stats(g) for g in split_groups(load_rows(run_dir))]


def summary(rows: list) -> str:
    if not rows:
        return "none"
    nv = sum(r["n_valid"] for r in rows)
    return (f"{len(rows)} groups, {sum(r['n'] for r in rows)} samples ({sum(r['excluded'] for r in rows)} excluded), "
            f"distinct/valid = {sum(r['distinct'] for r in rows) / nv if nv else 0:.2f}, mixed-reward groups = {sum(r['mixed'] for r in rows)}/{len(rows)}")


def main() -> int:
    print("# GRPO within-group variety (v2: by step+uid, discarded vs kept)\n\n(machine-written by scripts/s5_group_diversity_v2.py)\n")
    for d in sys.argv[1:]:
        rows = report(d)
        print(f"## {d}\n")
        for status, title in (("kept", "Kept groups (used by the trainer)"), ("discarded", "Discarded groups (flat, replaced by a refill)"), ("legacy", "Legacy rows (no uid; per task_id)")):
            sub = [r for r in rows if r["status"] == status]
            if not sub and status == "legacy":
                continue
            print(f"### {title}\n\n| step | uid | task | n (excluded) | distinct | first difference (msg, role) | rewards | mixed |\n|---|---|---|---|---|---|---|---|")
            for r in sub:
                print(f"| {r['step']} | {str(r['uid'])[:8]} | {r['task'][:60]} | {r['n']} ({r['excluded']}) | {r['distinct']} | {r['first_diff']} ({r['first_diff_role']}) | "
                      f"{','.join(f'{x:g}' for x in r['rewards'])}{' (debug)' if r['debug'] else ''} | {'yes' if r['mixed'] else 'no'} |")
            print(f"\nSummary {status}: {summary(sub)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
