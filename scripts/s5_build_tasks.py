#!/usr/bin/env python3
"""[telecom_boed] S5 G3: build the GRPO task set (verl dataset rows). CPU only.

Universe = train54 of configs/splits/sft_v1.json. Guards (hard refusal, never a silent drop of a user-supplied list): no dev20 id, no test-40 id,
no id whose FAULT SET equals a dev20 or test-40 fault set. Selection: tasks the teacher solves (pass rate >= --teacher_min over --teacher
result dirs), half where the student passes (rate >= --student_pass) and half where it fails; seeded, filled from the other bucket on shortfall.
Outputs (machine-written): <tag>.jsonl (+ .parquet if pyarrow), <tag>_smoke.jsonl, <tag>_selection.json (ids + stats).
Row = verl RLHFDataset row: prompt is a placeholder (the loop reads extra_info.task_id), agent_name selects the loop.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from telecom_boed.eval.metrics import parse_task_id  # noqa: E402
from telecom_boed.tau2_ext.register import train_safe  # noqa: E402

DATA_SOURCE = "telecom_boed/tau2_telecom"
AGENT = "tau2_telecom"


def fault_set(tid: str) -> tuple:
    return tuple(parse_task_id(tid)[1])


def _test_ids() -> set:
    from telecom_boed import paths

    return set(json.loads(paths.telecom_catalog_paths()[1].read_text())["test"])


def guard(ids, sp) -> None:
    """SystemExit('refus...') if any id is dev20 / test-40 / shares a dev20 or test-40 fault set."""
    dev, test = set(sp["dev20"]), _test_ids()
    bad_fs = {fault_set(t) for t in dev | test}
    bad = [t for t in ids if t in dev or t in test or fault_set(t) in bad_fs or not train_safe([t])]
    if bad:
        raise SystemExit(f"refusing unsafe task ids (dev20 / test-40 / shared fault set): {bad[:5]}")


def load_rates(paths_) -> dict:
    """task_id -> pass rate (reward>=1) over every simulation found. Accepts a results.json, a dir with results.json or with */results.json."""
    acc: dict = {}
    for p in map(Path, paths_):
        files = [p] if p.is_file() else ([p / "results.json"] if (p / "results.json").exists() else sorted(p.glob("*/results.json")))
        for f in files:
            for s in json.loads(f.read_text()).get("simulations", []):
                r = (s.get("reward_info") or {}).get("reward")
                acc.setdefault(s["task_id"], []).append(1.0 if r is not None and r >= 1.0 else 0.0)
    return {t: sum(v) / len(v) for t, v in acc.items()}


def select_tasks(teacher_paths, student_paths, sp, n=20, seed=0, teacher_min=0.5, student_pass=0.5):
    dev, test = set(sp["dev20"]), _test_ids()
    bad_fs = {fault_set(t) for t in dev | test}
    uni = [t for t in sp["train54"] if t not in dev and t not in test and fault_set(t) not in bad_fs and train_safe([t])]
    teach, stud = load_rates(teacher_paths), load_rates(student_paths)
    cand = sorted(t for t in uni if teach.get(t, 0.0) >= teacher_min)
    passed = [t for t in cand if stud.get(t, 0.0) >= student_pass]
    failed = [t for t in cand if stud.get(t, 0.0) < student_pass]
    rng = random.Random(seed)
    k = n // 2
    a = rng.sample(passed, min(k, len(passed)))
    b = rng.sample(failed, min(n - len(a), len(failed)))
    if len(a) + len(b) < n:  # shortfall in `failed`: fill from passed
        rest = [t for t in passed if t not in a]
        a += rng.sample(rest, min(n - len(a) - len(b), len(rest)))
    sel = sorted(a + b)
    guard(sel, sp)
    stats = {"seed": seed, "n": len(sel), "teacher_min": teacher_min, "student_pass": student_pass, "n_universe": len(uni),
             "n_teacher_solved": len(cand), "n_cand_student_passed": len(passed), "n_cand_student_failed": len(failed),
             "n_student_passed": sum(t in passed for t in sel), "n_student_failed": sum(t in failed for t in sel),
             "student_rate": {t: stud.get(t) for t in sel}, "teacher_rate": {t: teach.get(t) for t in sel}}
    return sel, stats


def verl_rows(ids, stats=None) -> list:
    return [{"data_source": DATA_SOURCE, "prompt": [{"role": "user", "content": t}], "agent_name": AGENT,
             "reward_model": {"style": "rule", "ground_truth": t}, "extra_info": {"index": i, "task_id": t, "split": "train54"}}
            for i, t in enumerate(ids)]


def write_outputs(ids, stats, out_dir, tag, smoke_n=2) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = verl_rows(ids)
    res = {}
    for name, rs in ((tag, rows), (f"{tag}_smoke", rows[:smoke_n])):
        p = out / f"{name}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rs))
        res["jsonl" if name == tag else "smoke_jsonl"] = str(p)
        try:
            import pandas as pd
            import pyarrow  # noqa: F401

            pd.DataFrame(rs).to_parquet(out / f"{name}.parquet")
            res["parquet" if name == tag else "smoke_parquet"] = str(out / f"{name}.parquet")
        except ImportError:
            pass
    sel = out / f"{tag}_selection.json"
    sel.write_text(json.dumps({"task_ids": ids, "stats": stats}, indent=1))
    res["selection"] = str(sel)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", nargs="+", required=True)
    ap.add_argument("--student", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tag", default="s5_tasks")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--smoke_n", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--teacher_min", type=float, default=0.5)
    ap.add_argument("--student_pass", type=float, default=0.5)
    a = ap.parse_args()
    sp = json.loads((Path(__file__).resolve().parents[1] / "configs" / "splits" / "sft_v1.json").read_text())
    sel, stats = select_tasks(a.teacher, a.student, sp, a.n, a.seed, a.teacher_min, a.student_pass)
    print(json.dumps({"stats": {k: v for k, v in stats.items() if "rate" not in k}, **write_outputs(sel, stats, a.out_dir, a.tag, a.smoke_n)}, indent=1))


if __name__ == "__main__":
    main()
