#!/usr/bin/env python3
"""[telecom_boed] v2 of scripts/telecom_status.py (immutable): same table, but a run that timed out (tau2 rc 124) or has fewer episodes than
planned is `status=incomplete` and `sims` reads `n=119/160 INCOMPLETE rc=124` (src/telecom_boed/eval/completeness.py, which reuses
metrics._events_summary). Default output dir results/status_v2 (v1 writes results/status). Same CLI:

    python3 -I telecom_boed/scripts/telecom_status_v2.py [--runs-dir ...] [--out ...] [--only SUBSTR]
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


v1 = _load("telecom_status_v1", HERE / "scripts" / "telecom_status.py")
from telecom_boed.eval.completeness import run_completeness  # noqa: E402

_orig = v1.summarize


def summarize(run: Path) -> dict:
    row = _orig(run)
    if row.get("status") == "ok":
        c = run_completeness(run)
        row["sims_n"], row["planned"], row["tau2_rc_checked"] = c["n"], c["planned"], c["rc"]
        if c["incomplete"]:
            row["status"] = "incomplete"
            row["sims"] = c["label"]
    return row


v1.summarize = summarize

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--out" not in argv:
        sys.argv += ["--out", str(HERE / "results" / "status_v2")]
    v1.main()
