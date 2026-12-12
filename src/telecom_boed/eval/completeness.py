"""[telecom_boed] Incomplete-run flag shared by scripts/guess_eval_v2.py and scripts/telecom_status_v2.py. Stdlib only.

A run is INCOMPLETE when tau2 exited rc 124 (timeout: job_info.txt `tau2_rc=124`, events.jsonl tau2_end rc / step_end exit_rc 124, via
metrics._events_summary) or when it has fewer episodes than planned = len(results.json tasks) x info.num_trials (fallback: run_meta
config spec num_trials x task_ids). Label example: `n=119/160 INCOMPLETE rc=124`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from telecom_boed.eval import metrics


def planned_episodes(results: dict, meta: Optional[dict]) -> Optional[int]:
    nt = (results.get("info") or {}).get("num_trials")
    tasks = results.get("tasks")
    if nt and tasks:
        return int(nt) * len(tasks)
    spec = ((meta or {}).get("run_config") or {}).get("spec") or {}
    if spec.get("num_trials") and spec.get("task_ids"):
        return int(spec["num_trials"]) * len(spec["task_ids"])
    return None


def run_completeness(run_dir: Path | str) -> dict:
    run = Path(run_dir)
    res_p = run / "results.json"
    results = json.loads(res_p.read_text()) if res_p.exists() else {}
    n = len(results.get("simulations") or [])
    meta = json.loads((run / "run_meta.json").read_text()) if (run / "run_meta.json").exists() else None
    info = (run / "job_info.txt").read_text(errors="replace") if (run / "job_info.txt").exists() else ""
    m = re.search(r"(?:^|\s)tau2_rc=(\d+)", info)
    rc = int(m.group(1)) if m else None
    ev_p = run / "events.jsonl"
    events = [json.loads(x) for x in ev_p.read_text(errors="replace").splitlines() if x.strip()] if ev_p.exists() else []
    es = metrics._events_summary(events, n) if events else {}
    if rc is None:
        rc = es.get("tau2_rc") if es.get("tau2_rc") is not None else es.get("step_exit_rc")
    timeout = rc == 124 or bool(es.get("timeout_event"))
    if timeout and rc is None:
        rc = 124
    planned = planned_episodes(results, meta)
    short = planned is not None and n < planned
    incomplete = bool(timeout or short or (rc not in (None, 0)))
    label = f"n={n}" + (f"/{planned}" if planned is not None else "") + (" INCOMPLETE" if incomplete else "")
    if incomplete and rc not in (None, 0):
        label += f" rc={rc}"
    return {"n": n, "planned": planned, "rc": rc, "timeout": timeout, "incomplete": incomplete, "label": label}
