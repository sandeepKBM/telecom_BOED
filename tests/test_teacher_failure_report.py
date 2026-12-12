"""[telecom_boed] S6 step 0 test: scripts/teacher_failure_report.py on the S0 fixture run (CPU only)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "teacher_failure_report.py"
FIX = Path(__file__).parent / "fixtures" / "S0"


@pytest.fixture(scope="module")
def tfr():
    spec = importlib.util.spec_from_file_location("teacher_failure_report", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_collect_and_summarize_fixture(tfr):
    eps = tfr.collect([str(FIX)])
    assert len(eps) == 2 and all(e["n_sidecar"] > 0 for e in eps)
    s = tfr.summarize(eps)
    assert s["n_episodes"] == 2
    tot = sum(v["n"] for v in s["intents"].values())
    assert tot == 2 and sum(v["passed"] for v in s["intents"].values()) == sum(e["success"] for e in eps)
    for e in eps:  # belief sets are consistent with the true faults
        if e["belief_missed"] is not None:
            assert set(e["belief_missed"]) <= set(e["faults"])
            assert not set(e["belief_invented"]) & set(e["faults"])


def test_missed_actions_and_labels(tfr):
    sim = {"reward_info": {"action_checks": [
        {"action": {"name": "reseat_sim_card", "arguments": {}}, "action_match": False},
        {"action": {"name": "grant_app_permission", "arguments": {"permission": "sms"}}, "action_match": True}]}}
    assert tfr._missed_actions(sim) == ["reseat_sim_card"]
    rec = {"decision": {"chosen": {"kind": "request_device", "actions": [{"tool": "toggle_airplane_mode"}]}}}
    assert tfr._chosen_label(rec) == "request_device:toggle_airplane_mode"
    assert tfr._chosen_label({"decision": {"phase": "lookup", "step": "ask"}}) == "lookup:ask"
    assert tfr._seq(["a", "a", "a", "b"]) == "a x3 > b"


def test_cli_writes_outputs(tfr, tmp_path):
    md, js = tmp_path / "r.md", tmp_path / "r.json"
    assert tfr.main([str(FIX), "--out-md", str(md), "--out-json", str(js)]) == 0
    assert md.read_text().startswith("# teacher_failure_report (machine-written")
    assert json.loads(js.read_text())["summary"]["n_episodes"] == 2
