"""[telecom_boed] S0 C1 + C3 tests: sidecar `fault_marginals` and the `boed-guess` agent (CPU only; generate() patched, no LLM)."""
from __future__ import annotations

import json

import pytest
from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.registry import Registry

from telecom_boed.learn.guess import GUESS_INSTRUCTION
from telecom_boed.tau2_ext import agents as A
from telecom_boed.tau2_ext import guess_agent as GA
from telecom_boed.testing.leakage_scan import check_deployable

from test_agents import FAULTS, WEIGHTS, SmallFilter, env_tools, fake_generate, msg_dump, small_factory  # noqa: F401  (fixture re-export)


@pytest.fixture(autouse=True)
def _clean_defaults():
    A.reset_configuration()
    yield
    A.reset_configuration()


def tool_msg(name="get_customer_by_phone", args=None, content=None):
    return AssistantMessage(role="assistant", content=content, cost=0.0,
                            tool_calls=[ToolCall(id="call_g1", name=name, arguments=args or {"phone_number": "555-123-2002"}, requestor="assistant")])


def make(env_tools, tmp_path, kind="boed-guess"):
    tools, policy = env_tools
    side = tmp_path / "sidecar.jsonl"
    la = {"temperature": 0.0, "boed_scorer": "dug", "boed_sidecar": str(side), "boed_filter_factory": small_factory(), "boed_time_budget_ms": None}
    return A.FACTORIES[kind](tools=tools, domain_policy=policy, llm="m", llm_args=la, task=None) if kind in A.FACTORIES else \
        GA.FACTORIES[kind](tools=tools, domain_policy=policy, llm="m", llm_args=la, task=None), side


def run(agent, monkeypatch, outs, first="My mobile data is slow. Please help."):
    monkeypatch.setattr("tau2.agent.llm_agent.generate", fake_generate(outs))
    st = agent.get_init_state([AssistantMessage.text("Hi! How can I help you today?")])
    got = []
    msg = UserMessage(role="user", content=first)
    for _ in outs:
        m, st = agent.generate_next_message(msg, st)
        got.append(m)
        msg = UserMessage(role="user", content="Okay, I did that.")
    return got, st


# --------------------------------------------------------------------------- C1
def test_fault_marginals_in_sidecar(monkeypatch, env_tools, tmp_path):
    agent, side = make(env_tools, tmp_path, kind="boed-plain")
    got, _ = run(agent, monkeypatch, [AssistantMessage.text("Could you please check Airplane Mode and tell me what you see?", cost=0.0)])
    d = json.loads(side.read_text().splitlines()[0])
    fm = d["parse"]["belief"]["fault_marginals"]
    assert all(0.0 <= v <= 1.0 for v in fm.values())
    exp: dict = {}
    for f, w in zip(FAULTS, WEIGHTS):
        for x in f:
            exp[x] = exp.get(x, 0.0) + w
    assert fm == {k: round(v, 4) for k, v in sorted(exp.items())}  # prior = sum of the weights of the hypotheses containing the fault
    assert fm["airplane_mode_on"] == pytest.approx(0.5) and fm["user_abroad_roaming_enabled_off"] == pytest.approx(0.15)
    # intents / top-k are unchanged and consistent: P(fault set) <= P(each of its faults)
    for fs, p in d["posterior_topk"]:
        assert all(p <= fm[f] + 1e-6 for f in fs)
    assert got[0].content.startswith("Could you please")  # decision unchanged: boed-plain still emits LLMAgent's message


# --------------------------------------------------------------------------- C3
def test_prompt_has_guess_instruction(env_tools, tmp_path):
    agent, _ = make(env_tools, tmp_path)
    assert GUESS_INSTRUCTION in agent.system_prompt and GUESS_INSTRUCTION in agent.domain_policy


def test_tool_call_turn(monkeypatch, env_tools, tmp_path):
    agent, side = make(env_tools, tmp_path)
    raw = tool_msg(content="<guess>airplane_mode_on 0.60; data_mode_off 0.30</guess>")
    got, st = run(agent, monkeypatch, [raw])
    out = got[0]
    assert out.content is None and out.tool_calls[0].name == "get_customer_by_phone"
    assert st.messages[-1].content == "<guess>airplane_mode_on 0.60; data_mode_off 0.30</guess>"  # state keeps the raw message
    p = json.loads(side.read_text().splitlines()[0])["parse"]
    assert p["guess"] == {"airplane_mode_on": 0.6, "data_mode_off": 0.3} and p["guess_ok"] is True
    assert p["raw_content"].startswith("<guess>") and "guess_only" not in p and "error" not in p
    assert p["emitted"]["kind"] == "agent_tool"  # the shadow parsed the stripped message


def test_text_turn(monkeypatch, env_tools, tmp_path):
    agent, side = make(env_tools, tmp_path)
    raw = AssistantMessage.text("<guess>airplane_mode_on 0.60</guess>\nCould you please check Airplane Mode and tell me what you see?", cost=0.0)
    got, st = run(agent, monkeypatch, [raw])
    assert "<guess>" not in got[0].content and got[0].content == "Could you please check Airplane Mode and tell me what you see?"
    assert "<guess>" in st.messages[-1].content
    p = json.loads(side.read_text().splitlines()[0])["parse"]
    assert p["guess_ok"] and p["emitted"]["kind"] == "request_device" and p["raw_content"].startswith("<guess>")


def test_guess_only_turn(monkeypatch, env_tools, tmp_path):
    agent, side = make(env_tools, tmp_path)
    raw = AssistantMessage.text("<guess>none</guess>", cost=0.0)
    got, st = run(agent, monkeypatch, [raw])
    assert got[0].content == "<guess>none</guess>"  # nothing else to send: the raw message goes out
    p = json.loads(side.read_text().splitlines()[0])["parse"]
    assert p["guess_only"] is True and p["guess"] == {} and p["guess_ok"] is True


def test_malformed_guess_and_no_guess(monkeypatch, env_tools, tmp_path):
    agent, side = make(env_tools, tmp_path)
    outs = [AssistantMessage.text("<guess>airplane mode probably</guess>\nCould you check Airplane Mode?", cost=0.0),
            AssistantMessage.text("Could you please toggle Data Mode on and tell me what you see?", cost=0.0)]
    got, st = run(agent, monkeypatch, outs)
    assert got[0].content == "Could you check Airplane Mode?" and "<guess>" in st.messages[-3].content
    assert got[1].content == outs[1].content
    ps = [json.loads(x)["parse"] for x in side.read_text().splitlines()]
    assert ps[0]["guess"] is None and ps[0]["guess_ok"] is False and ps[0]["raw_content"].startswith("<guess>airplane mode")
    assert ps[1]["guess"] is None and ps[1]["guess_ok"] is False
    assert all("error" not in p for p in ps)


def test_reject_repair_refused_and_registered(env_tools):
    tools, policy = env_tools
    for k in ("reject_phone_tools", "repair_invalid_user_tools"):
        with pytest.raises(ValueError):
            GA.FACTORIES["boed-guess"](tools=tools, domain_policy=policy, llm="m", llm_args={f"boed_{k}": 1}, task=None)
    reg = Registry()
    assert GA.register(reg) == ["boed-guess"] and GA.register(reg) == ["boed-guess"]
    assert "boed-guess" in reg.get_agents()
    from telecom_boed.tau2_ext import register
    assert "telecom_boed.tau2_ext.guess_agent" in register.PLUGIN_MODULES


def test_guess_agent_is_deployable_clean():
    rep = check_deployable(("telecom_boed.tau2_ext.guess_agent",))
    assert rep.ok, rep
