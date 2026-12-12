"""[telecom_boed] S5 G1/G3 tests (CPU, no LLM, no verl): learn/tau2_episode.py, learn/tau2_agent_loop.py, scripts/s5_build_tasks.py,
configs/verl/s5_grpo_basic.yaml.

(a) a scripted agent + scripted user through the real tau2 Orchestrator and through our async runner give the same message list, termination
    reason and reward (3 train tasks incl. a transfer task, plus max_steps and max_errors endings);
(b) token bookkeeping: the stream equals the SFT layout (render.render_episode) with mask 1 exactly on the sampled policy tokens (fake template +
    the real Qwen3 template when a tokenizer is found);
(c) the guess is stripped before the env / the user see the agent message but stays in the policy's own history;
(d) the task builder refuses dev20 / test-40 / dev-fault-set ids; the config only uses keys that exist in verl's reference config.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import re
from pathlib import Path

import pytest

from telecom_boed import paths
from telecom_boed.env import oracle_hidden
from telecom_boed.internals import capture
from telecom_boed.internals import prompts as P
from telecom_boed.learn import render as R
from telecom_boed.learn import tau2_episode as E
from telecom_boed.learn.guess import policy_with_guess

from tau2.agent.base_agent import HalfDuplexAgent
from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.runner.build import build_environment
from tau2.runner.simulation import run_simulation
from tau2.user.user_simulator_base import STOP, TRANSFER, HalfDuplexUser, UserState

FIX = Path(__file__).parent / "fixtures" / "W3-S10" / "e2e_task_ids.json"
GUESS = "<guess>airplane_mode_on 0.80; data_mode_off 0.20</guess>"
REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- scripts shared by the two runners
class Script:
    """Gold-replay script (same logic as tests/test_e2e_cpu.py): agent tool calls, user phone actions, then STOP / TRANSFER."""

    def __init__(self, task, errors: int = 0):
        self.pending = list(oracle_hidden.gold_actions(task))
        self.transfer = any(a.tool == "transfer_to_human_agents" for a in self.pending)
        self.errors_left = errors  # >0: the agent emits that many invalid tool calls first (tool error messages)
        self.n = 0

    def peek(self):
        return self.pending[0] if self.pending else None

    def pop(self):
        self.n += 1
        return self.pending.pop(0)


class OrchAgent(HalfDuplexAgent):
    def __init__(self, tools, domain_policy, script):
        super().__init__(tools, domain_policy)
        self.script = script

    def get_init_state(self, message_history=None):
        return list(message_history or [])

    def generate_next_message(self, message, state):
        s, a = self.script, self.script.peek()
        if s.errors_left > 0:
            s.errors_left -= 1
            s.n += 1
            return AssistantMessage(role="assistant", content=None,
                                    tool_calls=[ToolCall(id=f"t{s.n}", name="no_such_tool", arguments={}, requestor="assistant")]), state
        if a is not None and a.requestor == "assistant":
            x = s.pop()
            return AssistantMessage(role="assistant", content=None,
                                    tool_calls=[ToolCall(id=f"t{s.n}", name=x.tool, arguments=x.args_dict(), requestor="assistant")]), state
        if a is not None:
            return AssistantMessage(role="assistant", content=f"Please run {a.tool} on your phone."), state
        return AssistantMessage(role="assistant", content="Everything is done."), state

    def set_seed(self, seed):
        pass


class OrchUser(HalfDuplexUser):
    def __init__(self, script, tools=None, instructions=None):
        super().__init__(instructions=instructions, tools=tools)
        self.script = script

    def get_init_state(self, message_history=None):
        return UserState(system_messages=[], messages=list(message_history or []))

    def generate_next_message(self, message, state):
        s, a = self.script, self.script.peek()
        if a is not None and a.requestor == "user":
            x = s.pop()
            msg = UserMessage(role="user", content=None, tool_calls=[ToolCall(id=f"t{s.n}", name=x.tool, arguments=x.args_dict(), requestor="user")])
        elif a is not None:
            msg = UserMessage(role="user", content="Please go ahead.")
        else:
            msg = UserMessage(role="user", content=TRANSFER if s.transfer else STOP)
        state.messages.append(msg)
        return msg, state

    def set_seed(self, seed):
        pass


def tc_text(name, args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


def gens(script, guess=GUESS):
    """Text generators for our runner with the SAME decisions as OrchAgent / OrchUser (the policy text carries a guess block)."""
    g = (guess + "\n") if guess else ""

    async def policy(prompt_ids, messages, tools, max_tokens):
        s, a = script, script.peek()
        if s.errors_left > 0:
            s.errors_left -= 1
            return E.Generation(g + tc_text("no_such_tool", {}))
        if a is not None and a.requestor == "assistant":
            x = s.pop()
            return E.Generation(g + tc_text(x.tool, x.args_dict()))
        if a is not None:
            return E.Generation(g + f"Please run {a.tool} on your phone.")
        return E.Generation(g + "Everything is done.")

    async def user(messages, tools):
        s, a = script, script.peek()
        if a is not None and a.requestor == "user":
            x = s.pop()
            return E.Generation(tc_text(x.tool, x.args_dict()))
        if a is not None:
            return E.Generation("Please go ahead.")
        return E.Generation(TRANSFER if s.transfer else STOP)

    return policy, user


def canon(msgs):
    """Messages without ids / timestamps / cost; tool-call ids replaced by first-seen order."""
    ids: dict = {}

    def cid(x):
        return ids.setdefault(x, f"c{len(ids)}")

    out = []
    for m in msgs:
        d = {"role": m.role, "content": m.content}
        if m.role == "tool":
            d.update(id=cid(m.id), requestor=m.requestor, error=m.error)
        else:
            d["calls"] = [(cid(t.id), t.name, json.dumps(t.arguments, sort_keys=True), t.requestor) for t in (m.tool_calls or [])] or None
        out.append(d)
    return out


def task_by_id(task_id):
    return E.load_task(task_id)


def run_orch(task, script, **kw):
    env = build_environment("telecom")
    orch = Orchestrator(domain="telecom", agent=OrchAgent(env.get_tools(), env.get_policy(), script), user=OrchUser(script, tools=None, instructions=None),
                        environment=env, task=task, seed=1, **kw)
    return run_simulation(orch)


def run_ours(task, script, tok=None, **kw):
    policy, user = gens(script)
    cfg = E.EpisodeConfig(**kw)
    return asyncio.run(E.run_episode(task, policy, user, tok=tok, cfg=cfg))


@pytest.fixture(scope="module")
def ids():
    fx = json.loads(FIX.read_text())
    return {"gold": fx["task_ids"][:2], "transfer": fx["transfer"][0], "all": fx["task_ids"]}


# --------------------------------------------------------------------------- (a) parity with the tau2 Orchestrator
@pytest.mark.parametrize("which", [0, 1, "transfer"])
def test_parity_with_orchestrator_gold_replay(ids, which):
    tid = ids["transfer"] if which == "transfer" else ids["gold"][which]
    task = task_by_id(tid)
    sim = run_orch(task, Script(task), max_steps=200, max_errors=10)
    res = run_ours(task, Script(task), max_steps=200, max_errors=10)
    assert "eval_error" not in res.stats
    assert canon(res.messages) == canon(sim.messages)
    assert res.tau2_termination == sim.termination_reason.value == "user_stop"
    assert res.reward == sim.reward_info.reward == 1.0


def test_parity_max_steps_and_max_errors(ids):
    task = task_by_id(ids["gold"][0])
    sim = run_orch(task, Script(task), max_steps=5, max_errors=10)
    res = run_ours(task, Script(task), max_steps=5, max_errors=10)
    assert canon(res.messages) == canon(sim.messages)
    assert res.tau2_termination == sim.termination_reason.value == "max_steps" and res.reward == sim.reward_info.reward == 0.0
    sim = run_orch(task, Script(task, errors=3), max_steps=200, max_errors=2)
    res = run_ours(task, Script(task, errors=3), max_steps=200, max_errors=2)
    assert canon(res.messages) == canon(sim.messages)
    assert res.tau2_termination == sim.termination_reason.value == "too_many_errors" and res.reward == 0.0
    assert res.stats["tool_errors"] == 2


def test_skipping_a_gold_user_action_scores_like_tau2(ids):
    task = task_by_id(ids["gold"][1])

    def skip(s):
        s.pending = [a for a in s.pending if a.requestor != "user"][:]
        return s

    sim = run_orch(task, skip(Script(task)), max_steps=200, max_errors=10)
    res = run_ours(task, skip(Script(task)), max_steps=200, max_errors=10)
    assert canon(res.messages) == canon(sim.messages) and res.reward == sim.reward_info.reward


def test_empty_agent_message_is_a_scored_agent_error(ids):
    task = task_by_id(ids["gold"][0])

    async def policy(*a):
        return E.Generation("")

    async def user(*a):
        return E.Generation("hi")

    res = asyncio.run(E.run_episode(task, policy, user))
    assert res.ending == "agent_error" and res.tau2_termination == "agent_error" and res.reward == 0.0


def test_test40_task_is_refused():
    t40 = sorted(E.test40_ids())[0]
    with pytest.raises(RuntimeError, match="test-40"):
        E.load_task(t40)


# --------------------------------------------------------------------------- (c) the guess never reaches env / user
def test_guess_is_stripped_before_env_and_user_but_kept_in_policy_history(ids):
    task = task_by_id(ids["gold"][0])
    script = Script(task)
    policy, user = gens(script)
    seen_user, seen_policy = [], []

    async def user2(messages, tools):
        seen_user.append(json.dumps(messages))
        return await user(messages, tools)

    async def policy2(prompt_ids, messages, tools, max_tokens):
        seen_policy.append(messages)
        return await policy(prompt_ids, messages, tools, max_tokens)

    res = asyncio.run(E.run_episode(task, policy2, user2))
    assert res.reward == 1.0
    assert all("guess" not in json.dumps(m.model_dump()) for m in res.messages)  # trajectory = what env/user saw
    assert seen_user and all("<guess" not in s for s in seen_user)
    assert res.stats["guess_ok"] == res.stats["policy_turns"] > 0
    raw = [m for m in res.agent_history if m.role == "assistant" and m.content and "<guess>" in m.content]  # text turns keep the guess
    assert raw, "policy history must keep the guess"
    last = seen_policy[-1]  # a later prompt shows earlier raw guesses (like boed-guess training/inference)
    assert any(m["role"] == "assistant" and "<guess>" in (m.get("content") or "") for m in last)
    assert last[0]["role"] == "system" and "<guess>" in last[0]["content"]  # GUESS_INSTRUCTION is in the system prompt


def test_hermes_parser_matches_vllm_contract():
    assert E.parse_hermes("hello") == ("hello", [])
    c, calls = E.parse_hermes('g\n<tool_call>\n{"name": "f", "arguments": {"a": 1}}\n</tool_call>')
    assert c == "g\n" and calls == [{"name": "f", "arguments": {"a": 1}}]
    c, calls = E.parse_hermes('<tool_call>{"name": "f", "arguments": {}}</tool_call><tool_call>{"name": "g", "arguments": {"x": "y"}}')
    assert c is None and [x["name"] for x in calls] == ["f", "g"]
    assert E.parse_hermes('x <tool_call>{"name": "f"}</tool_call>') == ('x <tool_call>{"name": "f"}</tool_call>', [])  # invalid -> whole text


# --------------------------------------------------------------------------- (b) token bookkeeping
class FakeTok:
    """Word-level tokenizer + a Python port of the Qwen3 chat-template rules the stream depends on (think blocks only after the last user
    query, tool groups inside one user turn, non-thinking generation prefix)."""
    SPECIAL = ("<|im_start|>", "<|im_end|>")

    def __init__(self):
        self.vocab: dict = {}
        self.rx = re.compile(r"<\|im_start\|>|<\|im_end\|>|\w+|\s|[^\w\s]")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [self.vocab.setdefault(t, len(self.vocab)) for t in self.rx.findall(text)]}

    def decode(self, ids, skip_special_tokens=True):
        inv = {v: k for k, v in self.vocab.items()}
        return "".join(inv[i] for i in ids if not (skip_special_tokens and inv[i] in self.SPECIAL))

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, tokenize=False, enable_thinking=True, **kw):
        out, i0 = "", 0
        sys = ""
        if messages and messages[0]["role"] == "system":
            sys, i0 = messages[0]["content"], 1
        if tools:
            out += "<|im_start|>system\n" + sys + "\n\n# Tools\n" + "".join(json.dumps(t) + "\n" for t in tools) + "<|im_end|>\n"
        elif sys:
            out += f"<|im_start|>system\n{sys}<|im_end|>\n"
        last_q = max([i for i, m in enumerate(messages) if m["role"] == "user"] or [-1])
        for i in range(i0, len(messages)):
            m, r = messages[i], messages[i]["role"]
            if r == "user":
                out += f"<|im_start|>user\n{m['content']}<|im_end|>\n"
            elif r == "assistant":
                out += "<|im_start|>assistant\n"
                if i > last_q and i == len(messages) - 1:
                    out += R.THINK
                c = m.get("content") or ""
                out += c
                for tc in m.get("tool_calls") or []:
                    out += ("\n" if c else "") + "<tool_call>\n" + json.dumps({"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}) + "\n</tool_call>"
                    c = c or "x"
                out += "<|im_end|>\n"
            elif r == "tool":
                if messages[i - 1]["role"] != "tool":
                    out += "<|im_start|>user"
                out += "\n<tool_response>\n" + str(m["content"]) + "\n</tool_response>"
                if i + 1 >= len(messages) or messages[i + 1]["role"] != "tool":
                    out += "<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if enable_thinking is False else "")
        return out


def sft_layout(tok, res, policy_with_guess_on=True):
    """(ids, expected response mask) from learn/render.render_episode on the policy's own history."""
    pol, tools = P.load_env_inputs()
    sysm = {"role": "system", "content": P.system_prompt(policy_with_guess(pol))}
    from tau2.utils.llm_utils import to_litellm_messages

    msgs = [sysm] + capture.hf_messages(to_litellm_messages(res.agent_history))
    for m in msgs:  # sampled "text\n<tool_call>" -> parsed content "text\n" -> the template adds another "\n"; the stream keeps the sampled one
        if m["role"] == "assistant" and m.get("tool_calls") and m.get("content"):
            m["content"] = m["content"].rstrip("\n")
    train_idx = [i for i, m in enumerate(res.agent_history, start=1) if m.role == "assistant" and i > 1]
    samples, st = R.render_episode(tok, msgs, tools, train_idx, max_len=10**9)
    assert st["mode"] == "episode" and len(samples) == 1, st
    return samples[0], msgs, tools


def check_stream(tok, res):
    s, msgs, tools = sft_layout(tok, res)
    mine = res.prompt_ids + res.response_ids
    assert mine == s.input_ids[: len(mine)], "stream differs from the SFT layout"
    assert len(s.input_ids) - len(mine) == 1  # SFT keeps the final "\n" after <|im_end|>; the stream stops at <|im_end|>
    n_p = len(res.prompt_ids)
    nl = R.encode(tok, "\n")
    exp = []
    for text, loss in s.pieces[1:]:  # pieces[0] = first prompt; targets end with "<|im_end|>\n": the "\n" is not sampled (mask 0)
        if loss:
            assert text.endswith("\n")
            exp += [1] * len(R.encode(tok, text[:-1])) + [0] * len(nl)
        else:
            exp += [0] * len(R.encode(tok, text))
    exp = exp[:len(res.response_ids)]
    assert res.response_mask == exp
    assert len(res.response_mask) == len(res.response_ids) == len(res.response_logprobs)
    assert sum(res.response_mask) > 0 and all(m in (0, 1) for m in res.response_mask)
    return exp


def test_stream_equals_sft_layout_fake_template(ids):
    tok = FakeTok()
    task = task_by_id(ids["gold"][1])
    res = run_ours(task, Script(task), tok=tok, max_steps=200, max_errors=10)
    assert res.reward == 1.0 and res.ending == "user_stop"
    exp = check_stream(tok, res)
    # policy segments = exactly the policy-sampled ids: decode(mask==1 runs) == generated texts (+ guess)
    runs, cur = [], []
    for t, m in zip(res.response_ids, res.response_mask):
        if m:
            cur.append(t)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    texts = [tok.decode(r) for r in runs]
    assert len(texts) == res.stats["policy_turns"] and all(t.startswith("<guess>") for t in texts)  # mask-1 runs = the sampled texts
    assert len(exp) == len(res.response_mask)


def test_stream_mask_runs_match_policy_turns(ids):
    tok = FakeTok()
    task = task_by_id(ids["gold"][1])
    res = run_ours(task, Script(task), tok=tok, max_steps=200, max_errors=10)
    n_runs = sum(1 for k, m in enumerate(res.response_mask) if m and (k == 0 or not res.response_mask[k - 1]))
    assert n_runs == res.stats["policy_turns"]
    assert res.response_mask[0] == 1  # the first policy turn starts the response (prompt = first decision prompt)
    assert res.response_ids[-1] == tok.vocab["<|im_end|>"] or res.response_mask[-1] == 1


def real_tok():
    d = R.find_tokenizer_dir()
    if d is None:
        pytest.skip("Qwen3-8B tokenizer not found locally")
    return R.MiniTok(d)


def test_stream_equals_sft_layout_real_qwen3_template(ids):
    tok = real_tok()
    for tid in (ids["gold"][1], ids["transfer"]):
        task = task_by_id(tid)
        res = run_ours(task, Script(task), tok=tok, max_steps=200, max_errors=10)
        assert res.reward == 1.0 and res.ending == "user_stop"
        check_stream(tok, res)
        assert res.response_ids[-1] == R.encode(tok, "<|im_end|>")[0] or res.response_mask[-1] == 1


def test_response_budget_ends_episode_with_zero_reward(ids):
    tok = FakeTok()
    task = task_by_id(ids["gold"][1])
    res = run_ours(task, Script(task), tok=tok, response_budget=10)
    assert res.ending == "token_budget" and res.reward == 0.0 and res.tau2_termination == "max_steps"
    assert len(res.response_ids) <= 10 + 400  # the cap is checked before each policy turn; sampled text + env text of one turn may overshoot


def test_stream_error_when_template_does_not_extend():
    class Broken(FakeTok):
        n = 0

        def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, **kw):
            t = super().apply_chat_template(messages, tools=tools, add_generation_prompt=add_generation_prompt, **kw)
            if add_generation_prompt and len(messages) > 4:
                t = t.replace("<|im_start|>user", "<|im_start|>usr", 1)  # rewrites old history
            return t

    task = task_by_id(json.loads(FIX.read_text())["task_ids"][1])
    res = run_ours(task, Script(task), tok=Broken())
    assert res.ending == "stream_error" and res.reward == 0.0


# --------------------------------------------------------------------------- loop wiring with a fake server (verl stubs)
def test_agent_loop_wiring_with_fake_server(ids):
    from types import SimpleNamespace

    from telecom_boed.learn import tau2_agent_loop as L

    tok = FakeTok()
    tok.pad_token_id = 0
    task = task_by_id(ids["gold"][0])
    script = Script(task)
    policy, user = gens(script)
    calls = []

    class Server:
        """Routes by the use_lora flag: policy calls (adapter on) decode the scripted text; user calls (use_lora=False) likewise."""

        async def generate(self, request_id, *, prompt_ids, sampling_params, **kw):
            calls.append((kw.get("use_lora", True), len(prompt_ids), dict(sampling_params)))
            g = await (policy([], [], [], None) if kw.get("use_lora", True) else user([], None))
            ids_ = R.encode(tok, g.text + "<|im_end|>")
            return SimpleNamespace(token_ids=ids_, log_probs=[-0.5] * len(ids_), stop_reason="completed")

    cfg = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(prompt_length=10**6, response_length=10**6)),
                          get=lambda k, d=None: {"telecom_s5": {"max_steps": 200, "policy_max_tokens": 64}}.get(k, d))
    loop = L.Tau2TelecomAgentLoop(trainer_config=SimpleNamespace(config=cfg), server_manager=Server(), tokenizer=tok, processor=None)
    out = asyncio.run(loop.run({"temperature": 1.0, "top_p": 1.0, "top_k": -1, "logprobs": True}, extra_info={"task_id": ids["gold"][0]},
                               raw_prompt=[{"role": "user", "content": ids["gold"][0]}]))
    assert out.reward_score == 1.0
    assert tuple(out.extra_fields["reward_extra_info"]) == L.EXTRA_KEYS and out.extra_fields["reward_extra_info"]["ended_user_stop"] == 1.0
    assert len(out.response_ids) == len(out.response_mask) == len(out.response_logprobs)
    assert any(c[0] is False for c in calls) and any(c[0] is True for c in calls)  # user on base, policy on adapter
    assert all(c[2]["temperature"] == 0.0 for c in calls if c[0] is False)  # user: temperature 0
    assert all(c[2]["max_tokens"] <= 64 for c in calls if c[0] is True)
    assert sum(out.response_mask) == sum(1 for lp, m in zip(out.response_logprobs, out.response_mask) if m and lp == -0.5)  # logprobs only on mask 1
    assert not any(lp for lp, m in zip(out.response_logprobs, out.response_mask) if not m)


# --------------------------------------------------------------------------- (d) task builder + config
def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def sp():
    return json.loads((REPO / "configs" / "splits" / "sft_v1.json").read_text())


def fake_results(tmp_path, name, rates):
    d = tmp_path / name
    d.mkdir()
    sims = []
    for tid, rs in rates.items():
        sims += [{"task_id": tid, "reward_info": {"reward": r}} for r in rs]
    (d / "results.json").write_text(json.dumps({"simulations": sims}))
    return str(d)


def test_builder_selection_rule_and_guards(tmp_path, sp):
    B = load_script("s5_build_tasks")
    tr = sp["train54"]
    teacher = fake_results(tmp_path, "teacher", {t: [1.0, 1.0] for t in tr[:30]} | {t: [0.0, 0.0] for t in tr[30:]})
    student = fake_results(tmp_path, "student", {t: ([1.0, 1.0] if i % 2 == 0 else [0.0, 0.0]) for i, t in enumerate(tr)})
    sel, stats = B.select_tasks([teacher], [student], sp, n=20, seed=7)
    assert len(sel) == 20 and len(set(sel)) == 20 and set(sel) <= set(tr[:30])
    assert stats["n_student_passed"] == 10 and stats["n_student_failed"] == 10
    assert sel == B.select_tasks([teacher], [student], sp, n=20, seed=7)[0]  # seeded
    assert not set(sel) & set(sp["dev20"]) and not set(sel) & E.test40_ids()
    rows = B.verl_rows(sel, stats)
    r = rows[0]
    assert r["agent_name"] == "tau2_telecom" and r["prompt"] == [{"role": "user", "content": sel[0]}] and r["extra_info"]["task_id"] == sel[0]
    assert r["extra_info"]["index"] == 0 and r["data_source"] and r["reward_model"]["ground_truth"] == sel[0]
    out = B.write_outputs(sel, stats, tmp_path / "out", "s5_t", smoke_n=2)
    got = [json.loads(x) for x in Path(out["jsonl"]).read_text().splitlines()]
    assert [g["extra_info"]["task_id"] for g in got] == sel
    assert len(Path(out["smoke_jsonl"]).read_text().splitlines()) == 2
    assert json.loads(Path(out["selection"]).read_text())["task_ids"] == sel


def test_builder_refuses_dev_test_and_dev_faultset(sp):
    B = load_script("s5_build_tasks")
    dev, test = sp["dev20"][0], sorted(E.test40_ids())[0]
    for bad in (dev, test):
        with pytest.raises(SystemExit, match="refus"):
            B.guard([sp["train54"][0], bad], sp)
    # same fault set as a dev task under another intent / persona
    dev_f = dev.split("]", 1)[1].split("[", 1)[0]
    twin = "[service_issue]" + dev_f + "[PERSONA:None]"
    with pytest.raises(SystemExit, match="refus"):
        B.guard([twin], sp)
    B.guard(sp["train54"][:5], sp)  # clean ids pass


def test_builder_never_selects_unsafe_ids_even_if_runs_contain_them(tmp_path, sp):
    B = load_script("s5_build_tasks")
    tr = sp["train54"]
    bad = sp["dev20"][:3]
    rates = {t: [1.0] for t in tr[:12] + bad}
    teacher = fake_results(tmp_path, "t", rates)
    student = fake_results(tmp_path, "s", {t: [float(i % 2)] for i, t in enumerate(tr[:12] + bad)})
    sel, stats = B.select_tasks([teacher], [student], sp, n=10, seed=1)
    assert not set(sel) & set(bad) and set(sel) <= set(tr[:12])


def test_config_keys_exist_in_verl_reference_config():
    """Every key of configs/verl/s5_grpo_basic.yaml must exist in verl's generated reference config (or be one of our own sections)."""
    import yaml

    ref_p = Path("/common/users/ss5772/external/verl/verl/trainer/config/_generated_ppo_trainer.yaml")
    if not ref_p.exists():
        pytest.skip("verl reference clone not available")
    ref = yaml.safe_load(ref_p.read_text())
    cfg = yaml.safe_load((REPO / "configs" / "verl" / "s5_grpo_basic.yaml").read_text())
    own = {"hydra", "defaults", "telecom_s5"}
    ref.setdefault("actor_rollout_ref", {}).setdefault("rollout", {}).setdefault("n", 1)  # `n` lives in rollout.yaml, absent from the generated file
    missing = []

    def walk(c, r, path):
        for k, v in c.items():
            if not path and k in own:
                continue
            if not isinstance(r, dict) or k not in r:
                if k in ("override_config", "engine_kwargs", "apply_chat_template_kwargs") or (path and path[-1] in ("override_config", "engine_kwargs", "vllm", "apply_chat_template_kwargs")):
                    continue
                missing.append(".".join(path + [k]))
            elif isinstance(v, dict):
                walk(v, r[k], path + [k])

    walk(cfg, ref, [])
    assert not missing, missing
    assert cfg["algorithm"]["adv_estimator"] == "grpo" and cfg["actor_rollout_ref"]["rollout"]["n"] == 8
    assert cfg["actor_rollout_ref"]["model"]["lora_rank"] == 64 and cfg["actor_rollout_ref"]["model"]["lora_alpha"] == 128
    assert cfg["actor_rollout_ref"]["rollout"]["agent"]["default_agent_loop"] == "tau2_telecom"
    assert cfg["trainer"]["use_v1"] is False and cfg["actor_rollout_ref"]["actor"]["use_kl_loss"] is False
    loops = yaml.safe_load((REPO / "configs" / "verl" / "agent_loops_tau2.yaml").read_text())
    assert loops == [{"name": "tau2_telecom", "_target_": "telecom_boed.learn.tau2_agent_loop.Tau2TelecomAgentLoop"}]


def test_verl_present_loop_uses_real_base_class():
    if importlib.util.find_spec("verl") is None:
        pytest.skip("verl not installed (CPU env)")
    from verl.experimental.agent_loop.agent_loop import AgentLoopBase, _agent_loop_registry

    from telecom_boed.learn import tau2_agent_loop as L

    assert issubclass(L.Tau2TelecomAgentLoop, AgentLoopBase) and "tau2_telecom" in _agent_loop_registry
