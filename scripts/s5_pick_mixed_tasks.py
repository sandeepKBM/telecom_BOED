#!/usr/bin/env python3
"""[telecom_boed] S5: pick mixed-difficulty GRPO tasks (CPU only, machine-written). From a task jsonl built by scripts/s5_build_tasks.py
and its <tag>_selection.json (stats.student_rate = recorded student pass rate per task), keep tasks with LO < rate < HI (default 0 < r < 1:
the student sometimes fails), lowest rate first, at most --n; write <out>.jsonl (same rows, unchanged) and <out>_selection.json.
Refuses any test-40 id or fault set (tau2_ext.register.train_safe) and any dev20 id (configs/splits/sft_v1.json).
Usage: s5_pick_mixed_tasks.py --pool P.jsonl --selection P_selection.json --out OUT [--lo 0] [--hi 1] [--n 4]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from telecom_boed.tau2_ext.register import train_safe  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lo", type=float, default=0.0)
    ap.add_argument("--hi", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    rows = [json.loads(ln) for ln in open(a.pool) if ln.strip()]
    rate = json.load(open(a.selection))["stats"]["student_rate"]
    keep = sorted((r for r in rows if a.lo < rate.get(r["extra_info"]["task_id"], -1.0) < a.hi),
                  key=lambda r: (rate[r["extra_info"]["task_id"]], r["extra_info"]["task_id"]))[: a.n]
    if not keep:
        print(f"no task with {a.lo} < student_rate < {a.hi}", file=sys.stderr)
        return 1
    dev20 = set(json.load(open(Path(__file__).resolve().parents[1] / "configs" / "splits" / "sft_v1.json"))["dev20"])
    for r in keep:
        tid = r["extra_info"]["task_id"]
        if not train_safe([tid]) or tid in dev20:
            raise SystemExit(f"refused: not train-safe (test-40 id/fault set, or dev20): {tid}")
    out = Path(a.out)
    with open(out.with_suffix(".jsonl"), "x") as fh:
        for r in keep:
            fh.write(json.dumps(r) + "\n")
    sel = {"task_ids": [r["extra_info"]["task_id"] for r in keep], "student_rate": {r["extra_info"]["task_id"]: rate[r["extra_info"]["task_id"]] for r in keep},
           "pool": a.pool, "selection": a.selection, "lo": a.lo, "hi": a.hi, "n": a.n}
    with open(out.parent / f"{out.name}_selection.json", "x") as fh:
        json.dump(sel, fh, indent=1)
    print(f"wrote {out.with_suffix('.jsonl')} ({len(keep)} tasks; rates {[sel['student_rate'][t] for t in sel['task_ids']]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
