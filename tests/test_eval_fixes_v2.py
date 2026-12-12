"""[telecom_boed] CPU tests for the 2026-11-30 eval-tool fixes: match_v2 (bug 1), completeness (bug 2), unknown-tool regex (bug 3),
launch_v2 raw-CLI guard (bug 4). The last test of each group that touches real t40 runs skips when the run dir is absent."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from telecom_boed.eval import completeness
from telecom_boed.learn import match_v2
from telecom_boed.tau2_ext import launch_v2

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
SFT = RUNS / "t40_sftv2l_guess_ilabu_20261130_130018"
BASE = RUNS / "t40_base_guess_ilabu_20261130_144431"


def _ge2():
    spec = importlib.util.spec_from_file_location("guess_eval_v2", ROOT / "scripts" / "guess_eval_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ bug 1: pairing
def _sim(sid, seed, start, keys):
    return {"id": sid, "seed": seed, "start_time": start, "end_time": start, "messages": [], "_keys": keys}


def _grp(gid, seed, keys, n_before):
    return [{"sim_id": gid, "turn": t, "seeds": {"llm_seed": seed}, "parse": {"in_sha": k}} for t, k in enumerate(keys)]


@pytest.fixture
def fake_keys(monkeypatch):
    monkeypatch.setattr(match_v2, "sim_input_shas", lambda messages: messages)  # sim["messages"] holds the keys in these tests
    yield


def test_pairs_identical_inputs_by_seed_then_order(fake_keys):
    same = ["a", "b"]
    sims = [_sim("s3", 2, "10:03", same), _sim("s1", 1, "10:01", same), _sim("s2", 1, "10:02", same), _sim("u", 9, "10:00", ["z"])]
    for s in sims:
        s["messages"] = s.pop("_keys")
    side = []
    side += _grp("gU", 9, ["z"], 0)
    side += _grp("gA", 1, same, 0)   # first record position: gA before gB
    side += _grp("gB", 1, same, 0)
    side += _grp("gC", 2, same, 0)
    out, info = match_v2.match_by_input_v2(sims, side)
    assert info["n_matched"] == 4 and info["unmatched"] == []
    assert out["u"][0]["sim_id"] == "gU"                      # unique
    assert out["s3"][0]["sim_id"] == "gC"                     # seed class of size 1: exact
    assert (out["s1"][0]["sim_id"], out["s2"][0]["sim_id"]) == ("gA", "gB")   # order inside a seed class (start_time vs first position)
    assert (info["n_unique"], info["n_seed"], info["n_order"]) == (1, 1, 2)
    out_e, _ = match_v2.match_by_input_v2(sims, side, order="end")
    assert out_e["s1"][0]["sim_id"] == "gA"


def test_orphan_group_does_not_block_and_unequal_component_stays_unmatched(fake_keys):
    sims = [_sim("s1", 1, "1", ["a", "b"]), _sim("s2", 1, "2", ["a", "b"])]
    for s in sims:
        s["messages"] = s.pop("_keys")
    side = _grp("g1", 1, ["a", "b"], 0) + _grp("g2", 1, ["a", "b"], 0) + _grp("orph", 1, ["a"], 0)  # shorter turn count: no candidate
    out, info = match_v2.match_by_input_v2(sims, side)
    assert info["n_matched"] == 2
    out2, info2 = match_v2.match_by_input_v2(sims, _grp("g1", 1, ["a", "b"], 0))  # 2 sims, 1 group: not paired
    assert info2["n_matched"] == 0 and len(info2["unmatched"]) == 2


@pytest.mark.skipif(not SFT.exists(), reason="t40 run dir absent")
def test_sftv2l_all_160_matched_and_reviewer_numbers():
    a = _ge2().evaluate(SFT)
    assert a["n"] == 160 and a["matched"] == 160
    assert a["brier_last"] == pytest.approx(0.1334, abs=5e-5) and a["brier_filter_last"] == pytest.approx(0.1143, abs=5e-5)
    assert a["mae_vs_filter"] == pytest.approx(0.0962, abs=5e-5) and a["set_match_last"] == pytest.approx(0.081, abs=5e-4)
    assert a["incomplete"] is False
    alt = _ge2().evaluate(SFT, order="end")      # order-sensitivity: the other tiebreak gives the same numbers
    assert alt["brier_last"] == pytest.approx(a["brier_last"], abs=1e-4)


@pytest.mark.skipif(not BASE.exists(), reason="t40 run dir absent")
def test_base_all_119_matched_and_flagged_incomplete():
    a = _ge2().evaluate(BASE)
    assert a["matched"] == 119 and a["n"] == 119 and a["incomplete"] is True
    assert a["row_label"] == "n=119/160 INCOMPLETE rc=124"


# ------------------------------------------------------------------ bug 2: completeness
def _run(tmp_path, n, planned_trials=2, ntasks=2, rc_line=None, events=None):
    (tmp_path / "results.json").write_text(json.dumps({"info": {"num_trials": planned_trials}, "tasks": [{}] * ntasks,
                                                       "simulations": [{}] * n}))
    if rc_line:
        (tmp_path / "job_info.txt").write_text(f"run=x\n{rc_line}\n")
    if events is not None:
        (tmp_path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return tmp_path


def test_complete_run_not_flagged(tmp_path):
    c = completeness.run_completeness(_run(tmp_path, 4, rc_line="tau2_rc=0 tau2_wall_s=5"))
    assert not c["incomplete"] and c["label"] == "n=4/4"


def test_rc124_flagged_from_job_info(tmp_path):
    c = completeness.run_completeness(_run(tmp_path, 3, rc_line="tau2_rc=124 tau2_wall_s=14401"))
    assert c["incomplete"] and c["label"] == "n=3/4 INCOMPLETE rc=124"


def test_rc124_flagged_from_events_only(tmp_path):
    c = completeness.run_completeness(_run(tmp_path, 4, events=[{"phase": "step_start"}, {"phase": "step_end", "exit_rc": 124}]))
    assert c["incomplete"] and c["rc"] == 124 and c["timeout"]


def test_short_run_without_rc_flagged(tmp_path):
    c = completeness.run_completeness(_run(tmp_path, 2))
    assert c["incomplete"] and c["label"] == "n=2/4 INCOMPLETE"


# ------------------------------------------------------------------ bug 3: unknown tool
def _tool_sim(contents):
    msgs, i = [{"role": "user", "content": "hi"}], 0
    for c in contents:
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "name": "t", "arguments": {}}]})
        msgs.append({"role": "tool", "id": f"c{i}", "requestor": "assistant", "error": c is not None, "content": c or "ok"})
        i += 1
    return {"messages": msgs}


def test_unknown_tool_counts_only_tau2_message():
    sim = _tool_sim(["Error: Tool 'check_apn_settings' not found.", "Error: Customer with phone number 1234567890 not found",
                     "Error: Tool 'x' not found. extra", None])
    calls, ok, unknown = _ge2().tool_validity(sim)
    assert (calls, ok, unknown) == (4, 1, 1)


# ------------------------------------------------------------------ bug 4: raw-CLI guard
RUN = ["run", "--domain", "telecom", "--task-set-name", "telecom"]


@pytest.mark.parametrize("extra", [["--task-split-name", "test"], ["--task-split-name=test"], ["--task-split-name", "base"],
                                   ["--task-split-name=small"], ["--task-split-name", "full"], [], ["--task-split", "test"]])
def test_guard_refuses_test_bearing_or_missing_split(extra):
    with pytest.raises(SystemExit):
        launch_v2._guard(RUN + extra, eval_final=False)


@pytest.mark.parametrize("extra", [["--task-split-name", "train"], ["--task-split-name=train"]])
def test_guard_allows_train(extra):
    launch_v2._guard(RUN + extra, eval_final=False)


@pytest.mark.parametrize("extra", [[], ["--task-split-name=test"], ["--task-split-name", "base"]])
def test_guard_allows_with_eval_final(extra):
    launch_v2._guard(RUN + extra, eval_final=True)


def test_guard_workers_equals_form_refused():
    with pytest.raises(SystemExit):
        launch_v2._guard(RUN + ["--task-split-name", "train", "--workers=4"], eval_final=False)
