"""[telecom_boed] S0 C8 test: scripts/guess_eval.py on a fixture run (CPU only)."""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "guess_eval.py"
FIX = Path(__file__).parent / "fixtures" / "S0"


@pytest.fixture(scope="module")
def ge():
    spec = importlib.util.spec_from_file_location("guess_eval", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_guess_eval_fixture_run(ge, tmp_path):
    # the fixture is a teacher-like run (no guess fields): filter columns work, guess columns are empty
    a = ge.evaluate(FIX)
    assert a["n"] == 2 and a["matched"] == 2 and a["pass"] == 1.0
    assert a["guess_parse_rate"] is None and a["guess_only_turns"] == 0
    assert a["brier_filter_last"] is not None and a["valid_tool_rate"] is not None
    md = ge.render_md([a])
    assert "| arm |" in md and "machine-written" in md


def test_guess_eval_with_guess_fields(ge, tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    shutil.copy(FIX / "results.json", d / "results.json")
    recs = [json.loads(x) for x in open(FIX / "sidecar.jsonl")]
    for r in recs:
        fm = r["parse"]["belief"]["fault_marginals"]
        r["parse"]["guess"] = {k: v for k, v in fm.items() if v >= 0.05}
        r["parse"]["guess_ok"] = True
    recs[0]["parse"]["guess"], recs[0]["parse"]["guess_ok"] = None, False
    recs[1]["parse"]["guess_only"] = True
    (d / "sidecar.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    a = ge.evaluate(d)
    n_turns = len(recs)
    assert a["guess_field_turns"] == n_turns and a["guess_parse_rate"] == pytest.approx((n_turns - 1) / n_turns)
    assert a["guess_only_turns"] == 1
    # guess == filter marginals (>= 0.05) -> same Brier as the filter's at the last turn, tiny MAE (dropped faults < 0.05)
    assert a["brier_last"] == pytest.approx(a["brier_filter_last"], abs=1e-4)
    assert a["mae_vs_filter"] is not None and a["mae_vs_filter"] < 0.02
    assert a["set_match_last"] == 1.0 and a["set_match_last_n"] == 2  # true faults 0.2+... < 0.5 at the last turn? see below
    assert a["brier_by_turn"][0]["turn"] == 1


def test_cli_writes_outputs(ge, tmp_path):
    out_md, out_json = tmp_path / "t.md", tmp_path / "t.json"
    assert ge.main([str(FIX), "--out-md", str(out_md), "--out-json", str(out_json)]) == 0
    assert json.loads(out_json.read_text())[0]["n"] == 2 and out_md.read_text().startswith("# guess_eval")
