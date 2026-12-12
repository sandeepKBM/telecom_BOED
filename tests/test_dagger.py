"""[telecom_boed] S4 D1-D3 tests (CPU only): shadow-teacher labels (tau2_ext/dagger_agent.py), DAgger rows (learn/build_dagger.py), run configs."""
from __future__ import annotations

import json

import pytest
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.registry import Registry

from telecom_boed.tau2_ext import agents as A
from telecom_boed.tau2_ext import belief_script as B
from telecom_boed.tau2_ext import dagger_agent as DA
from telecom_boed.testing.leakage_scan import check_deployable

import test_belief_script as TB
from test_agents import SmallFilter, env_tools, fake_generate, small_factory  # noqa: F401  (fixture re-export)


@pytest.fixture(autouse=True)
def _clean_defaults():
    A.reset_configuration()
    yield
    A.reset_configuration()


# --------------------------------------------------------------------------- D1: teacher-label parity
def _no_budget(monkeypatch):
    """Deterministic controller: no wall-clock budget (the teacher's 2000 ms budget can change depth)."""
    orig = B.BoedScriptAgent.__init__

    def init(self, tools, domain_policy, llm, llm_args=None):
        orig(self, tools=tools, domain_policy=domain_policy, llm=llm, llm_args={**(llm_args or {}), "boed_time_budget_ms": None})

    monkeypatch.setattr(B.BoedScriptAgent, "__init__", init)


def _same(label, out):
    if out.tool_calls:
        tc = out.tool_calls[0]
        return label["kind"] == "tool" and label["tool"] == tc.name and label["arguments"] == dict(tc.arguments)
    return label["kind"] == "text" and label["content"] == out.content


@pytest.mark.parametrize("tid", [t for t in TB.TRAIN if "ACTION" not in TB.BYID[t]["evaluation_criteria"]["reward_basis"]][:3])
def test_teacher_label_parity_on_teacher_history(monkeypatch, tid):
    """At every turn the label computed by a TeacherShadow that only saw the teacher's own history equals what the teacher emitted."""
    _no_budget(monkeypatch)
    shadows: dict = {}
    seen: list = []
    orig = B.BoedScriptAgent.generate_next_message

    def spy(self, message, state):
        ep = self._episode(state)
        sh = shadows.setdefault(id(state), DA.TeacherShadow(track_claims=True))
        sh.observe(message)
        out, st = orig(self, message, state)
        lab = sh.label(ep)
        phase = ep.records[-1].decision.get("phase")
        seen.append((lab["phase"], phase, _same(lab, out), lab.get("err")))
        sh.emitted(out, ep.last)
        return out, st

    monkeypatch.setattr(B.BoedScriptAgent, "generate_next_message", spy)
    _, _, _, n, _ = TB._episode(tid)
    assert len(seen) == n and n > 3
    assert all(ok for _, _, ok, _ in seen), seen
    assert all(e is None for *_, e in seen)
    assert all(a == b for a, b, _, _ in seen if b is not None)  # the label's phase is the teacher's phase
    assert {"lookup", "boed"} <= {a for a, *_ in seen}


# --------------------------------------------------------------------------- D1: student != teacher
def make_dagger(env_tools, tmp_path):
    tools, policy = env_tools
    side = tmp_path / "sidecar.jsonl"
    la = {"temperature": 0.0, "boed_scorer": "reach", "boed_sidecar": str(side), "boed_filter_factory": small_factory(),
          "boed_time_budget_ms": None, "boed_config": TB.V2}
    return DA.FACTORIES["boed-guess-dagger"](tools=tools, domain_policy=policy, llm="m", llm_args=la, task=None), side


GUESS = "<guess>airplane_mode_on 0.50; data_mode_off 0.30</guess>\n"
LOOP = GUESS + "Could you please check the status bar and tell me what you see?"


def run_student(agent, monkeypatch, outs, users):
    monkeypatch.setattr("tau2.agent.llm_agent.generate", fake_generate(outs))
    st = agent.get_init_state([AssistantMessage.text("Hi! How can I help you today?")])
    got = []
    for out, u in zip(outs, users):
        m, st = agent.generate_next_message(u, st)
        got.append(m)
    return got


def test_student_loop_gets_different_teacher_label(monkeypatch, env_tools, tmp_path):
    agent, side = make_dagger(env_tools, tmp_path)
    users = [UserMessage(role="user", content="My mobile data is slow. Please help."),
             UserMessage(role="user", content="The status bar shows full signal, no airplane icon."),
             UserMessage(role="user", content="The status bar shows full signal, no airplane icon.")]
    got = run_student(agent, monkeypatch, [AssistantMessage.text(LOOP, cost=0.0) for _ in users], users)
    assert all("<guess>" not in g.content for g in got)  # the student's decisions are unchanged (the guess is stripped as in boed-guess)
    recs = [json.loads(x) for x in side.read_text().splitlines()]
    assert len(recs) == 3
    t0 = recs[0]["parse"]["teacher"]
    assert t0["phase"] == "lookup" and t0["kind"] == "text" and t0["content"] == B.ASK_PHONE and t0["err"] is None
    for r in recs[1:]:
        t = r["parse"]["teacher"]
        assert t["err"] is None and t["phase"] in ("lookup", "boed")
        assert not (t["kind"] == "text" and t["content"] == r["parse"]["emitted"].get("text"))  # != the student's repeated check
    assert all("belief" in r["parse"] and r["parse"]["belief"]["fault_marginals"] for r in recs)


def test_student_tool_call_is_tracked(monkeypatch, env_tools, tmp_path):
    """The student looks the customer up on its own; the teacher then asks for the line (state follows the student's history)."""
    agent, side = make_dagger(env_tools, tmp_path)
    call = AssistantMessage(role="assistant", content=GUESS.strip(), cost=0.0, tool_calls=[
        ToolCall(id="c1", name="get_customer_by_phone", arguments={"phone_number": "555-123-2002"}, requestor="assistant")])
    cust = '{"customer_id": "C1001", "line_ids": ["L1001", "L1002"], "bill_ids": ["B1"]}'
    users = [UserMessage(role="user", content="My data is slow, my number is 555-123-2002."),
             ToolMessage(id="c1", role="tool", content=cust, requestor="assistant")]
    run_student(agent, monkeypatch, [call, AssistantMessage.text(LOOP, cost=0.0)], users)
    t = [json.loads(x)["parse"]["teacher"] for x in side.read_text().splitlines()]
    assert t[0]["kind"] == "tool" and t[0]["tool"] == "get_customer_by_phone" and t[0]["arguments"] == {"phone_number": "555-123-2002"}
    assert t[1]["kind"] == "tool" and t[1]["tool"] == "get_details_by_id" and t[1]["arguments"] == {"id": "L1001"}


def test_dagger_registered_and_deployable_clean():
    reg = Registry()
    assert DA.register(reg) == ["boed-guess-dagger"] and DA.register(reg) == ["boed-guess-dagger"]
    from telecom_boed.tau2_ext import register
    assert "telecom_boed.tau2_ext.dagger_agent" in register.PLUGIN_MODULES
    rep = check_deployable(("telecom_boed.tau2_ext.dagger_agent",))  # not in DEPLOYABLE_MODULES (test_leakage asserts its size), like guess_agent
    assert rep.ok, rep


# --------------------------------------------------------------------------- D2: build_dagger
from telecom_boed.eval import metrics  # noqa: E402
from telecom_boed.internals import prompts  # noqa: E402
from telecom_boed.learn import build_dagger as BD  # noqa: E402
from telecom_boed.learn import render as R  # noqa: E402
from telecom_boed.learn import splits as S  # noqa: E402
from telecom_boed.learn.guess import format_guess, policy_with_guess  # noqa: E402

SP = S.load_splits()
TID = SP["pool"][0]
PHONE_USER = "My mobile data is slow, my number is 555-123-2002."
STATUS_USER = "The status bar shows full signal, no airplane icon."


def _dump(m: AssistantMessage) -> dict:
    d = {"role": "assistant", "content": m.content}
    if m.tool_calls:
        d["tool_calls"] = [{"id": t.id, "name": t.name, "arguments": dict(t.arguments)} for t in m.tool_calls]
    return d


def synth_sim(env_tools, tmp_path, tid, outs, users, sid):
    """Run the dagger student on fake inputs (one shared sidecar file); -> results.json-style sim dict."""
    agent, side = make_dagger(env_tools, tmp_path)
    got = run_student(agent, __import__("pytest").MonkeyPatch(), outs, users)
    msgs = [{"role": "assistant", "content": metrics.GREETING}]
    for u, g in zip(users, got):
        msgs.append({"role": "user", "content": u.content} if isinstance(u, UserMessage)
                    else {"role": "tool", "id": u.id, "requestor": "assistant", "content": u.content})
        msgs.append(_dump(g))
    return {"id": sid, "task_id": tid, "trial": 0, "messages": msgs, "reward_info": {"reward": 0.0}}, side


def write_run(path, sims, side_text):
    path.mkdir(parents=True, exist_ok=True)
    (path / "results.json").write_text(json.dumps({"simulations": sims, "tasks": []}))
    (path / "sidecar.jsonl").write_text(side_text)


def loop_run(env_tools, tmp_path, n=12, tid=TID, sid="s1"):
    outs = [AssistantMessage.text(LOOP, cost=0.0) for _ in range(n)]
    users = [UserMessage(role="user", content=PHONE_USER)] + [UserMessage(role="user", content=STATUS_USER) for _ in range(n - 1)]
    return synth_sim(env_tools, tmp_path, tid, outs, users, sid)


@pytest.fixture(scope="module")
def policy_tools():
    return prompts.load_env_inputs()


def test_rows_format_loop_dedupe_and_render_parity(env_tools, tmp_path, policy_tools):
    policy, tools = policy_tools
    sim, side = loop_run(env_tools, tmp_path)
    recs = [json.loads(x) for x in side.read_text().splitlines()]
    rows, why, cnt, phases = BD.episode_dagger_rows(sim, recs, policy, tools, set(SP["dev20"]))
    assert why is None
    # a student looping on one check: the identical (history suffix, label) state is kept at most MAX_DUP times -> 3 rows (turn 0, then 2 of the loop)
    assert cnt["dropped_loop_dup"] >= 8 and [r["reason"] for r in rows] == ["disagree"] * len(rows) and len(rows) <= 2 + 1 + 1
    r0 = rows[0]
    sysm = r0["messages"][0]
    assert sysm["role"] == "system" and sysm["content"] == prompts.system_prompt(policy_with_guess(policy))
    assert r0["messages"][1]["content"] == metrics.GREETING and r0["train_idx"] == [len(r0["messages"]) - 1]
    # build_sft's target format: format_guess(marginals) + "\n" + text; tool call: the guess line only
    fm0 = recs[0]["parse"]["belief"]["fault_marginals"]
    t0 = recs[0]["parse"]["teacher"]
    assert t0["kind"] == "tool" and t0["tool"] == "get_customer_by_phone"
    tgt = r0["messages"][r0["train_idx"][0]]
    assert tgt["content"] == format_guess(fm0) and tgt["tool_calls"][0]["function"]["name"] == "get_customer_by_phone"
    assert tgt["tool_calls"][0]["function"]["arguments"] == {"phone_number": "555-123-2002"}
    # a later row: history contains the student's RAW earlier turn (guess included); text target = guess + "\n" + teacher text
    later = next(r for r in rows[1:])
    prev = [m for m in later["messages"][:-1] if m["role"] == "assistant"][1]  # [0] is the scripted greeting
    assert prev["content"] == recs[0]["parse"]["raw_content"] and prev["content"].startswith("<guess>")
    tl = recs[later["turn"]]["parse"]["teacher"]
    exp = format_guess(recs[later["turn"]]["parse"]["belief"]["fault_marginals"])
    if tl["kind"] == "text":
        assert later["messages"][-1]["content"] == exp + "\n" + tl["content"]
    else:
        assert later["messages"][-1]["content"] == exp
    # render parity (needs the Qwen3 tokenizer files)
    d = R.find_tokenizer_dir("Qwen/Qwen3-8B")
    if d is None:
        pytest.skip("Qwen3-8B tokenizer not found")
    tok = R.load_tokenizer(d)
    for r in rows:
        assert R.check_context_parity(tok, r["messages"], r["tools"], r["train_idx"]) == []
        ss, st = R.render_episode(tok, r["messages"], r["tools"], r["train_idx"])
        assert len(ss) == 1 and st["mode"] == "episode" and ss[0].n_target > 0
    rows2, _, c2, _ = BD.episode_dagger_rows(sim, recs, policy, tools, set(SP["dev20"]), tok=tok, max_len=50)  # nothing fits in 50 tokens
    assert rows2 == [] and c2["dropped_too_long"] == len(rows)


def test_agreeing_turns_sampled_deterministically(env_tools, tmp_path, policy_tools):
    policy, tools = policy_tools
    # first turn: the student asks for the phone like the teacher does (agrees); the rest is a loop
    outs = [AssistantMessage.text(GUESS + B.ASK_PHONE, cost=0.0)] + [AssistantMessage.text(LOOP, cost=0.0) for _ in range(3)]
    users = [UserMessage(role="user", content="My mobile data is slow."), UserMessage(role="user", content=PHONE_USER)] + \
            [UserMessage(role="user", content=STATUS_USER) for _ in range(2)]
    sim, side = synth_sim(env_tools, tmp_path, TID, outs, users, "s1")
    recs = [json.loads(x) for x in side.read_text().splitlines()]
    assert BD.agrees(sim["messages"][2], recs[0]["parse"]["teacher"]) and not BD.agrees(sim["messages"][4], recs[1]["parse"]["teacher"])
    a = BD.episode_dagger_rows(sim, recs, policy, tools, set(SP["dev20"]))
    b = BD.episode_dagger_rows(sim, recs, policy, tools, set(SP["dev20"]))
    assert a[0] == b[0] and a[2] == b[2]
    n_agree_rows = sum(r["reason"] == "agree_sampled" for r in a[0])
    assert n_agree_rows + a[2]["dropped_agree_not_sampled"] == 1  # exactly the one agreeing turn went through the sampler
    assert (n_agree_rows == 1) == (BD._u(BD.SEED, TID, 0, 0) < BD.AGREE_P)
    hits = sum(BD._u(BD.SEED, f"t{i}", 0, 3) < BD.AGREE_P for i in range(2000))
    assert 0.15 < hits / 2000 < 0.25  # ~20 %
    assert a[3]["lookup"] == [4, 1]  # phase bookkeeping: 4 lookup-phase turns, the student agreed on one


def test_dev_testset_and_unmatched_dropped(env_tools, tmp_path, policy_tools):
    policy, tools = policy_tools
    dev = set(SP["dev20"])
    split = json.loads(S.paths.telecom_catalog_paths()[1].read_text())
    test_id = split["test"][0]
    for tid, want in ((SP["dev20"][0], "dev_task"), (test_id, None), ("garbage", "bad_task_id")):
        sim, side = loop_run(env_tools, tmp_path, n=2, tid=tid)
        recs = [json.loads(x) for x in side.read_text().splitlines()]
        rows, why, _, _ = BD.episode_dagger_rows(sim, recs, policy, tools, dev)
        assert rows == []
        if want:
            assert why == want
        else:
            assert why in ("not_train_safe", "dev_task", "dev_faultset")  # test-40 never yields rows
    sim, _ = loop_run(env_tools, tmp_path, n=2)
    assert BD.episode_dagger_rows(sim, None, policy, tools, dev)[1] == "unmatched"
    # a dev FAULT SET under another intent/persona is dropped too
    d0 = SP["dev20"][0]
    twin = d0.replace(d0.split("]")[0] + "]", "[service_issue]", 1)
    assert BD.episode_dagger_rows({"task_id": twin, "messages": []}, [], policy, tools, dev)[1] in ("dev_faultset", "not_train_safe", "bad_task_id")


def test_teacher_err_and_missing_label_dropped(env_tools, tmp_path, policy_tools):
    policy, tools = policy_tools
    sim, side = loop_run(env_tools, tmp_path, n=3)
    recs = [json.loads(x) for x in side.read_text().splitlines()]
    recs[0]["parse"]["teacher"]["err"] = "boom"
    del recs[1]["parse"]["teacher"]
    rows, why, cnt, _ = BD.episode_dagger_rows(sim, recs, policy, tools, set(SP["dev20"]))
    assert why is None and cnt["dropped_teacher_err"] == 1 and cnt["dropped_no_teacher"] == 1 and len(rows) == 1 and rows[0]["turn"] == 2


def test_build_and_cli_end_to_end(env_tools, tmp_path, policy_tools, monkeypatch):
    sim1, side = loop_run(env_tools, tmp_path / "a", n=12, sid="s1")
    sim2, side2 = loop_run(env_tools, tmp_path / "b", n=6, tid=SP["pool"][1], sid="s2")
    simd, side3 = loop_run(env_tools, tmp_path / "c", n=3, tid=SP["dev20"][0], sid="s3")
    run = tmp_path / "run"
    write_run(run, [sim1, sim2, simd], "".join(p.read_text() for p in (side, side2, side3)))
    out, st = tmp_path / "d.jsonl", tmp_path / "st.json"
    assert BD.main([str(run), "--out", str(out), "--stats", str(st)]) == 0
    stats = json.loads(st.read_text())
    rows = list(prompts.read_jsonl(str(out)))
    assert stats["episodes_seen"] == 3 and stats["episodes_matched_to_sidecar"] == 3 and stats["episodes_dropped"]["dev_task"] == 1
    assert stats["rows"] == len(rows) > 0 and sum(stats["rows_by_reason"][k] for k in ("disagree", "agree_sampled")) == len(rows)
    assert all(r["task_id"] != SP["dev20"][0] for r in rows) and stats["teacher_phase_counts"]["lookup"] > 0
    assert stats["student_agreement_by_phase"]["lookup"]["rate"] == 0.0
    BD.main([str(run), "--out", str(tmp_path / "d2.jsonl"), "--stats", str(tmp_path / "st2.json")])
    assert (tmp_path / "d2.jsonl").read_text() == out.read_text()  # deterministic


# --------------------------------------------------------------------------- D3: run configs
@pytest.mark.parametrize("name,n_ids,trials,model,conc,steps", [
    ("s4_dagger_student_train54", 54, 1, "hosted_vllm/sft", 6, 100), ("s4_dagger_student_pool200", 200, 1, "hosted_vllm/sft", 6, 100),
    ("s4_sft2_guess_dev20", 20, 2, "hosted_vllm/sft2", 3, 200)])
def test_s4_run_configs(name, n_ids, trials, model, conc, steps):
    from telecom_boed.tau2_ext import register
    from telecom_boed.testing.leakage_scan import parse_task_id
    spec, _ = register.load_run_config(S.RUNS_DIR / f"{name}.yaml")
    ids = list(spec.task_ids)
    assert len(ids) == n_ids == len(set(ids)) and spec.num_trials == trials and spec.llm.model == model
    assert spec.max_concurrency == conc and spec.max_steps == steps and spec.eval_final is False and spec.llm.temperature == 0.0
    assert register.train_safe(ids)
    dev = set(SP["dev20"])
    if name.endswith("dev20"):
        assert set(ids) == dev and spec.agent == "boed-guess"
        s3, _ = register.load_run_config(S.RUNS_DIR / "s3_sft_guess_dev20.yaml")
        assert spec.agent_kwargs == s3.agent_kwargs and spec.boed_config == s3.boed_config and spec.seed == s3.seed
        return
    assert spec.agent == "boed-guess-dagger" and spec.seed == 400 and spec.agent_kwargs == {"scorer": "reach", "time_budget_ms": 2000}
    assert not set(ids) & dev and not {parse_task_id(t)[1] for t in ids} & {parse_task_id(t)[1] for t in dev}
    if name.endswith("train54"):
        assert ids == SP["train54"]
    else:
        import random
        assert ids == random.Random(20261116).sample(SP["pool"], 200)
