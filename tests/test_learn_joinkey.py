"""Join key (2026-11-16): tau2_ext.agents.input_sha (agent side, logged in the sidecar) == learn.build_sft.sim_input_shas (results.json side)."""
from __future__ import annotations

from tau2.data_model.message import MultiToolMessage, ToolMessage, UserMessage

from telecom_boed.eval import metrics
from telecom_boed.learn.build_sft import match_by_input, sim_input_shas
from telecom_boed.tau2_ext.agents import input_sha

from test_agents import env_tools  # noqa: F401  (fixture re-export)


def _episode(phone: str) -> list[dict]:
    return [
        {"role": "assistant", "content": metrics.GREETING},
        {"role": "user", "content": f"My number is {phone}"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "name": "get_customer_by_phone", "arguments": {"phone_number": phone}}]},
        {"role": "tool", "id": "c1", "requestor": "assistant", "content": f'{{"customer_id": "C-{phone}"}}'},
        {"role": "assistant", "content": "Please toggle airplane mode."},
        {"role": "user", "content": "Done."},
        {"role": "assistant", "content": "Thanks."},
    ]


def test_agent_and_results_keys_agree():
    ep = _episode("555-1")
    agent_side = [
        input_sha(UserMessage(role="user", content="My number is 555-1")),
        input_sha(ToolMessage(id="c1", role="tool", content='{"customer_id": "C-555-1"}', requestor="assistant")),
        input_sha(UserMessage(role="user", content="Done.")),
    ]
    assert sim_input_shas(ep) == agent_side
    assert all(agent_side)


def test_multitool_key_is_ordered_concat():
    a = ToolMessage(id="a", role="tool", content="A", requestor="assistant")
    b = ToolMessage(id="b", role="tool", content="B", requestor="assistant")
    multi = MultiToolMessage(role="tool", tool_messages=[a, b])
    msgs = [{"role": "assistant", "content": metrics.GREETING}, {"role": "user", "content": "x"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "name": "t", "arguments": {}}, {"id": "b", "name": "t", "arguments": {}}]},
            {"role": "tool", "id": "a", "requestor": "assistant", "content": "A"},
            {"role": "tool", "id": "b", "requestor": "assistant", "content": "B"},
            {"role": "assistant", "content": "ok"}]
    assert sim_input_shas(msgs)[-1] == input_sha(multi)
    assert input_sha(None) is None


def test_match_by_input_pairs_identical_agent_text_episodes():
    """Two episodes with identical agent turns but different inputs (the case the signature matcher cannot separate)."""
    sims = [{"id": "s1", "messages": _episode("555-1")}, {"id": "s2", "messages": _episode("555-2")}]
    side = []
    for gid, sim in (("g2", sims[1]), ("g1", sims[0])):
        for t, k in enumerate(sim_input_shas(sim["messages"]), start=1):
            side.append({"sim_id": gid, "turn": t, "parse": {"in_sha": k}})
    side.append({"sim_id": "orphan", "turn": 1, "parse": {"in_sha": "deadbeefdeadbeef"}})
    m = match_by_input(sims, side)
    assert {k: v[0]["sim_id"] for k, v in m.items()} == {"s1": "g1", "s2": "g2"}


# ------------------------------------------------------------------ every agent path logs the key of its own input
def test_script_teacher_logs_in_sha_every_turn(monkeypatch):
    import test_belief_script as TB
    from telecom_boed.tau2_ext import belief_script as BS
    seen = []
    orig = BS.BoedScriptAgent.generate_next_message

    def spy(self, message, state):
        seen.append(input_sha(message))
        return orig(self, message, state)

    monkeypatch.setattr(BS.BoedScriptAgent, "generate_next_message", spy)
    tid = [t for t in TB.TRAIN if "ACTION" not in TB.BYID[t]["evaluation_criteria"]["reward_basis"]][0]
    _, _, _, n, agent = TB._episode(tid)
    got = [r.parse.get("in_sha") for r in agent.records]
    assert len(got) == n == len(seen) and all(got) and got == seen


def test_plain_and_guess_agents_log_in_sha(monkeypatch, env_tools, tmp_path):
    import json as _json
    import test_guess_agent as TG
    from tau2.data_model.message import AssistantMessage
    for kind in ("boed-plain", "boed-guess"):
        sub = tmp_path / kind
        sub.mkdir()
        agent, side = TG.make(env_tools, sub, kind=kind)
        TG.run(agent, monkeypatch, [AssistantMessage.text("Please check Airplane Mode.", cost=0.0),
                                    AssistantMessage.text("Thanks, all set.", cost=0.0)])
        recs = [_json.loads(x) for x in side.read_text().splitlines()]
        assert [r["parse"]["in_sha"] for r in recs] == [input_sha(UserMessage(role="user", content=c))
                                                        for c in ("My mobile data is slow. Please help.", "Okay, I did that.")]


def test_match_by_input_pairs_identical_repeats_only_when_content_equal():
    sims = [{"id": "a", "messages": _episode("555-1")}, {"id": "b", "messages": _episode("555-1")}]
    keys = sim_input_shas(sims[0]["messages"])

    def grp(gid, extra):
        return [{"sim_id": gid, "turn": t, "timings": {"x": t * 0.1 + len(gid)}, "parse": {"in_sha": k, "belief": {"fault_marginals": {"f": extra}}}}
                for t, k in enumerate(keys, start=1)]
    same = grp("g1", 0.5) + grp("g2", 0.5)
    m = match_by_input(sims, same)
    assert sorted(v[0]["sim_id"] for v in m.values()) == ["g1", "g2"]
    diff = grp("g1", 0.5) + grp("g2", 0.7)
    assert match_by_input(sims, diff) == {}
