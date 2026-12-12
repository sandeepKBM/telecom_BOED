"""[telecom_boed] S6 F1 `oracle-teacher-shadow`: same actions as oracle-teacher, plus one shadow sidecar record per turn. CPU only (FakeUser
from test_oracle_agent executes requests on the real tau2 env, no LLM)."""
from __future__ import annotations

import pytest
from tau2.data_model.message import ToolMessage, UserMessage

from telecom_boed.env import particles as P
from telecom_boed.env import snapshot as S
from telecom_boed.env.hypotheses import hypothesis_by_key
from telecom_boed.env.oracle_hidden import true_key
from telecom_boed.rollout import oracle_agent as O
from telecom_boed.rollout import oracle_shadow_agent as OS
from telecom_boed.tau2_ext import register as R
from telecom_boed.testing.leakage_scan import check_deployable
from test_oracle_agent import BYID, TRAIN, FakeUser  # noqa: E402  (same directory)
from test_teacher_fixes import V4

LA = {"boed_config": str(V4), "boed_time_budget_ms": None}


def _run(agent, tid, max_steps=120):
    task = BYID[tid]
    hyp = hypothesis_by_key(true_key(task))
    env = S.restore(P.build_state(hyp))
    state = agent.get_init_state()
    user = FakeUser(env, task)
    msg_in = UserMessage(role="user", content=task["user_scenario"]["instructions"]["reason_for_call"])
    out_sig, transferred = [], False
    for _ in range(max_steps):
        out, state = agent.generate_next_message(msg_in, state)
        if out.tool_calls:
            tc = out.tool_calls[0]
            out_sig.append(("tool", tc.name, tuple(sorted((tc.arguments or {}).items()))))
            transferred |= tc.name == O.TRANSFER_TOOL
            tm = env.get_response(tc)
            msg_in = ToolMessage(id=tc.id, role="tool", content=tm.content, requestor="assistant", error=tm.error)
            continue
        out_sig.append(("text", out.content))
        r = user.reply(out.content)
        if r.startswith("###"):
            break
        msg_in = UserMessage(role="user", content=r)
    return out_sig, P.grade(S.snapshot(env), hyp, transferred), hyp


MMS = [t for t in TRAIN if t.startswith("[mms_issue]") and "ACTION" not in BYID[t]["evaluation_criteria"]["reward_basis"]][:2]


@pytest.mark.parametrize("tid", MMS)
def test_shadow_same_actions_and_one_record_per_turn(tid):
    base_sig, base_grade, _ = _run(O.OracleTeacherAgent([], "policy", BYID[tid]), tid)
    sh = OS._make([], "policy", llm="none", llm_args=LA, task=BYID[tid])
    sig, grade, hyp = _run(sh, tid)
    assert sig == base_sig and grade == base_grade == 1.0       # the shadow never changes the oracle
    recs = [r.model_dump() if hasattr(r, "model_dump") else dict(r.__dict__) for r in sh.records]
    assert len(recs) == len(sig)
    assert all((r["parse"] or {}).get("in_sha") for r in recs)
    assert all("emitted" in (r["parse"] or {}) for r in recs)
    bel = [((r["parse"] or {}).get("belief") or {}) for r in recs]
    assert all(b.get("fault_marginals") and b.get("fault_origin_marginals") for b in bel)  # build_sft drops episodes with a gap
    assert not any(b.get("fault_origin_error") for b in bel)
    assert bel[0]["fault_origin_marginals"] == bel[0]["fault_marginals"]  # no repair yet: both fields agree
    tk = set(true_key(BYID[tid])[1])
    om = bel[-1]["fault_origin_marginals"]
    assert sum(om.get(f, 0) for f in tk) / len(tk) > 0.7         # origin tracking keeps the start faults through merges
    assert all(r["decision"]["mode"] == "oracle" for r in recs)


def test_origin_tracking_changes_no_belief(monkeypatch):
    tid = MMS[0]
    sh = OS._make([], "policy", llm="none", llm_args=LA, task=BYID[tid])
    sig, _, _ = _run(sh, tid)
    from telecom_boed.belief.filter import ParticleFilter
    monkeypatch.setattr(ParticleFilter, "_track_origin", lambda *a, **k: None)
    off = OS._make([], "policy", llm="none", llm_args=LA, task=BYID[tid])
    sig_off, _, _ = _run(off, tid)
    assert sig == sig_off
    a, b = sh._last_ep.belief, off._last_ep.belief
    assert [(p.hyp_key, p.state.key, p.weight) for p in a.particles] == [(p.hyp_key, p.state.key, p.weight) for p in b.particles]
    assert (a.v, a.kappa, a.cost, a.step) == (b.v, b.kappa, b.cost, b.step)


def test_guards_and_registration():
    assert "oracle-teacher-shadow" in R.ORACLE_AGENTS and "telecom_boed.rollout.oracle_shadow_agent" in R.PLUGIN_MODULES
    with pytest.raises(R.ConfigError):
        R.check_oracle_allowed("oracle-teacher-shadow", "train", True, MMS)  # refused under eval_final
    with pytest.raises(Exception):
        check_deployable("telecom_boed.rollout.oracle_shadow_agent")      # privileged: not deployable


def test_launcher_payload_with_oracle_kwargs():
    """The launcher passes agent_kwargs (oracle knobs such as max_reasks) inside the `_boed` payload; the shadow must not
    hand them to BoedSettings (s6f1smk 62065951 failed every task with `unknown boed setting(s) ['max_reasks']`)."""
    tid = MMS[0]
    la = {R.BOED_KEY: {"agent_kwargs": {"max_reasks": 2}, "boed_config": str(V4)}, "boed_time_budget_ms": None}
    sh = OS._make([], "policy", llm="none", llm_args=la, task=BYID[tid])
    assert sh.max_reasks == 2
    sig, grade, _ = _run(sh, tid)
    assert grade == 1.0 and len(sh.records) == len(sig)
