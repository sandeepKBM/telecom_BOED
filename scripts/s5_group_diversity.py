#!/usr/bin/env python3
"""[telecom_boed] S5 GRPO within-group variety (machine-written). Reads episodes_*.jsonl (agent-loop dumps; one row per sample) from
one or more run dirs, groups samples by task_id (= one GRPO group per step when STEPS=1), and reports per group: samples, distinct
transcripts (role + content + tool-call names/args; ids and timestamps ignored), the earliest message index where any two samples
differ and that message's role, reward values (debug_score when S5_DEBUG_REWARD was on) and whether the rewards are mixed.
Usage: s5_group_diversity.py RUN_DIR [RUN_DIR ...]   (RUN_DIR holds episodes/ or the jsonl files)"""
import glob
import json
import os
import sys


def _key(m: dict) -> str:
    d = {"role": m.get("role"), "content": m.get("content")}
    if m.get("tool_calls"):
        d["tc"] = [((t.get("function") or t).get("name"), (t.get("function") or t).get("arguments")) for t in m["tool_calls"]]
    return json.dumps(d, sort_keys=True, default=str)


def _first_diff(a: list, b: list):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def report(run_dir: str) -> list:
    files = sorted(glob.glob(os.path.join(run_dir, "episodes", "*.jsonl")) + glob.glob(os.path.join(run_dir, "episodes_*.jsonl")))
    groups: dict = {}
    for f in files:
        for ln in open(f):
            r = json.loads(ln)
            groups.setdefault(r["task_id"], []).append(r)
    out = []
    for tid, rows in groups.items():
        seqs = [[_key(m) for m in r.get("messages", [])] for r in rows]
        distinct = len({json.dumps(s) for s in seqs})
        first, role = None, "-"
        for i in range(len(seqs)):
            for j in range(i + 1, len(seqs)):
                k = _first_diff(seqs[i], seqs[j])
                if k is not None and (first is None or k < first):
                    first = k
                    role = (rows[i]["messages"][k].get("role") if k < len(rows[i]["messages"]) else "end")
        rew = [float(r["debug_score"]) if r.get("debug_reward") else float(r.get("reward", 0.0)) for r in rows]
        out.append({"task": tid, "n": len(rows), "distinct": distinct, "first_diff": first, "first_diff_role": role,
                    "rewards": rew, "mixed": len(set(rew)) > 1, "debug": any(r.get("debug_reward") for r in rows)})
    return out


def main() -> int:
    print("# GRPO within-group variety\n\n(machine-written by scripts/s5_group_diversity.py)\n")
    for d in sys.argv[1:]:
        rows = report(d)
        print(f"## {d}\n\n| task | n | distinct transcripts | first difference (msg, role) | rewards | mixed |\n|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['task'][:70]} | {r['n']} | {r['distinct']} | {r['first_diff']} ({r['first_diff_role']}) | "
                  f"{','.join(f'{x:g}' for x in r['rewards'])}{' (debug)' if r['debug'] else ''} | {'yes' if r['mixed'] else 'no'} |")
        if rows:
            n = sum(r["n"] for r in rows)
            print(f"\nSummary: {len(rows)} groups, {n} samples, distinct/n = {sum(r['distinct'] for r in rows) / n:.2f}, "
                  f"mixed-reward groups = {sum(r['mixed'] for r in rows)}/{len(rows)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
