"""[telecom_boed] S6 teacher fixes (boed_v3_tmpl_rollout): heuristic done_key, script mms_prereq / resume_if_suspended. CPU only.

Each switch is off by default, so the v2 behaviour must be unchanged; with v3 each switch must do what results/analysis/
teacher_failures_s1.md asked for.
"""
from __future__ import annotations

import pytest
import yaml

from telecom_boed import paths
from telecom_boed.contracts import CandidateAction, DecisionKind
from telecom_boed.decide import heuristics as H
from telecom_boed.tau2_ext import belief_script as BS

V2 = paths.CONFIG_DIR / "boed_v2_tmpl_rollout.yaml"
V3 = paths.CONFIG_DIR / "boed_v3_tmpl_rollout.yaml"
V4 = paths.CONFIG_DIR / "boed_v4_tmpl_rollout.yaml"


def _cfg(p):
    return yaml.safe_load(p.read_text())


def _grants():
    sms = next(CandidateAction(DecisionKind.REQUEST_DEVICE, (a,), None, t) for a, t in BS.EXTRA_DEVICE
               if a.tool == "grant_app_permission" and a.args_dict()["permission"] == "sms")
    sto = next(CandidateAction(DecisionKind.REQUEST_DEVICE, (a,), None, t) for a, t in BS.EXTRA_DEVICE
               if a.tool == "grant_app_permission" and a.args_dict()["permission"] == "storage")
    return sms, sto


def test_done_key_parse():
    assert H.done_by_action({}) is False
    assert H.done_by_action({"heuristic": {"done_key": "tool"}}) is False
    assert H.done_by_action({"heuristic": {"done_key": "action"}}) is True
    with pytest.raises(ValueError):
        H.done_by_action({"heuristic": {"done_key": "args"}})


@pytest.mark.parametrize("cfgfile,storage_done", [(V2, True), (V3, False)])
def test_grant_storage_after_grant_sms(monkeypatch, cfgfile, storage_done):
    monkeypatch.setattr(H, "p_repaired", lambda belief, grader: 0.0)
    hs = H.HeuristicScorer(grader=None, cfg=_cfg(cfgfile))
    sms, sto = _grants()
    hs.mark_done(sms)
    s = hs.score(belief=None, candidates=[sms, sto])
    assert s[0] == -1e9
    assert (s[1] == -1e9) is storage_done  # v2: same tool name counts as done (the bug); v3: storage is still open


def test_script_options_v2_off_v3_on():
    off = {"mms_prereq": False, "resume_if_suspended": False, "skip_repeat_checks": False}
    assert BS.script_options(_cfg(V2)) == off and BS.script_options({}) == off
    assert BS.script_options(_cfg(V3)) == {"mms_prereq": True, "resume_if_suspended": True, "skip_repeat_checks": False}
    assert BS.script_options(_cfg(V4)) == {"mms_prereq": True, "resume_if_suspended": True, "skip_repeat_checks": True}
    with pytest.raises(ValueError):
        BS.script_options({"script": {"typo": True}})


def _tools(cands):
    return [c.actions[0].tool for c in cands if c.actions]


def test_mms_prereq_adds_sim_and_roaming_only_for_mms():
    off = BS.device_candidates(["mms_issue"])
    on = BS.device_candidates(["mms_issue"], mms_prereq=True)
    assert "reseat_sim_card" not in _tools(off) and "toggle_roaming" not in _tools(off)
    assert {"check_sim_status", "reseat_sim_card", "toggle_roaming"} <= set(_tools(on))
    assert _tools(on)[:len(off)] != [] and set(_tools(off)) <= set(_tools(on))
    md = ["mobile_data_issue"]
    assert _tools(BS.device_candidates(md, mms_prereq=True)) == _tools(BS.device_candidates(md))  # no mms intent: unchanged
    both = BS.device_candidates(["mms_issue", "service_issue"], mms_prereq=True)
    assert len(_tools(both)) == len(set((c.kind, c.actions) for c in both))  # still de-duplicated


def test_resume_line_gated_by_line_status():
    sc = BS._Script()
    sc.customer_id, sc.line_id = "C1", "L1"
    tools = lambda gate: _tools(BS.BoedScriptAgent.backend_candidates(None, sc, resume_if_suspended=gate))
    assert "resume_line" in tools(False)          # v2 behaviour: always offered
    sc.line_status = "Active"
    assert "resume_line" not in tools(True)       # v3: not on an active line
    sc.line_status = "Suspended"
    assert "resume_line" in tools(True)


def test_skip_repeat_checks_until_state_change():
    sc = BS._Script()
    cands = BS.device_candidates(["mms_issue"], mms_prereq=True)
    by = {c.actions[0].tool: c for c in cands if c.actions}
    perm, sim = next(c for c in cands if c.actions and c.actions[0].tool == "check_app_permissions"), by["check_sim_status"]
    fix = next(c for c in cands if c.actions and c.actions[0].tool == "grant_app_permission")
    assert not BS.is_repeat_check(perm, sc)
    BS.note_checks(sc, perm)
    BS.note_checks(sc, sim)
    assert BS.is_repeat_check(perm, sc) and BS.is_repeat_check(sim, sc)
    assert not BS.is_repeat_check(fix, sc)                      # a state-changing action is never skipped
    BS.note_checks(sc, fix)                                     # state changed: checks are offered again
    assert not BS.is_repeat_check(perm, sc) and not BS.is_repeat_check(sim, sc)
    claim = CandidateAction(DecisionKind.CLAIM_RESOLVED, (), None, "x")
    assert not BS.is_repeat_check(claim, sc)                    # action-less candidates are never skipped
    BS.note_checks(sc, None)                                    # no-op
