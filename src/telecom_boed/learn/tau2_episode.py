"""[telecom_boed] S5 G1: pure-python episode runner for GRPO rollouts (no verl / torch import).

Runs ONE tau2 telecom episode with injectable async generators:
    policy_generate(prompt_ids, messages, tools, max_tokens) -> Generation   (the trained policy; `boed-guess` prompt)
    user_generate(messages, tools) -> Generation                             (the tau2 user simulator's LLM, adapter OFF in the trainer)
and the real tau2 pieces: environment + tools, `UserSimulator` state / flip_roles / stop rule, the tau2 evaluator (EvaluationType.ALL).

It is the tau2 `Orchestrator` (half duplex, orchestrator/orchestrator.py:483-896) re-written as an async state machine:
same routing (AGENT/ENV -> USER, USER/ENV -> AGENT, AGENT/USER -> ENV), same step counting, same termination checks
(`_check_termination` :734-750: max_steps, max_errors; user ###STOP### / ###TRANSFER### / ###OUT-OF-SCOPE### = USER_STOP), same first
scripted agent message, same tool-error counting. tests/test_tau2_episode.py compares message lists, termination and reward with the real
Orchestrator on train tasks.

Deliberate differences (each one stated here, none changes a message that a successful tau2 run would contain):
  * An agent / user message with neither text nor tool calls ends the episode (AGENT_ERROR / USER_ERROR, reward 0). tau2 raises ValueError in
    `message.validate()`, which aborts the whole simulation; a trainer needs a scored episode.
  * `token_budget`: when the response-token budget of the trainer is used up, the episode ends (tau2 reason MAX_STEPS, so reward 0).
  * `stream_error`: the incremental token stream could not be extended consistently with the chat template (reward 0, mask zeroed by the caller).
  * Tool-call ids are `call_<n>` (vLLM mints random ids); ids are opaque to tau2 and the evaluator.
  * No wall-clock timeout, no seeds passed to the LLMs (the trainer samples).

The guess: the policy's text keeps its `<guess>...</guess>` block in the agent's own history and in its tokens (mask 1); the message that tau2
and the user simulator see is `tau2_ext.guess_agent.strip_guess(raw)` (identical to `boed-guess`). The guess gets no reward term.

Tokens: `TemplateStream` builds ONE sequence per episode with the layout of learn/render.decision_pieces (the SFT layout):
    P_1 (mask 0) | T_1 sampled ids (mask 1) | \\n D_1 GEN (mask 0) | T_2 (mask 1) | ...
T_k are the ids the policy sampled (kept verbatim); D_k is the text between decisions, taken from per-turn chat-template renders with the
empty think blocks removed (as in SFT), so a long episode never re-renders history. It uses the duck-typed tokenizer of render.py
(`apply_chat_template`, `__call__`), so tests can fake it.

Import rule (telecom_boed/__init__.py): tau2 is imported lazily, after `ensure_tau2()` has checked TAU2_DATA_DIR and applied env/tau2_patches.
"""
from __future__ import annotations

import asyncio
import copy
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from telecom_boed.internals import capture
from telecom_boed.internals import prompts as P
from telecom_boed.learn import render as R
from telecom_boed.learn.guess import policy_with_guess

IM_END = "<|im_end|>"
TRANSFER_TOOL = "transfer_to_human_agents"
ENDINGS = ("user_stop", "agent_stop", "max_steps", "too_many_errors", "agent_error", "user_error", "token_budget", "stream_error")


# --------------------------------------------------------------------------- interfaces
@dataclass
class Generation:
    """One model output. `text` = decoded text WITHOUT the end token. `token_ids` = sampled ids (with the end token when the model stopped);
    None for scripted generators (the runner then encodes text + <|im_end|>)."""
    text: str
    token_ids: Optional[list[int]] = None
    finish_reason: Optional[str] = None  # "stop" | "length" | None
    extra: dict = field(default_factory=dict)


PolicyGenerate = Callable[[list[int], list[dict], list[dict], Optional[int]], Awaitable[Generation]]
UserGenerate = Callable[[list[dict], Optional[list[dict]]], Awaitable[Generation]]


@dataclass
class EpisodeConfig:
    max_steps: int = 200  # configs/runs/s3_*: 200
    max_errors: int = 10
    with_guess: bool = True  # policy prompt = policy_with_guess(policy); strip the guess before tau2 / the user see the message
    response_budget: Optional[int] = None  # max response tokens (stream); None = unlimited
    policy_max_tokens: Optional[int] = None  # per-turn cap passed to policy_generate
    seed: Optional[int] = None


@dataclass
class EpisodeResult:
    task_id: str
    messages: list  # tau2 trajectory (what a tau2 run would save), turn_idx set
    ending: str  # one of ENDINGS
    tau2_termination: str  # tau2 TerminationReason value used for grading
    reward: float
    reward_info: Any
    prompt_ids: list[int]
    response_ids: list[int]
    response_mask: list[int]
    stats: dict
    agent_history: list = field(default_factory=list)  # the policy's own (raw, guess included) history
    response_logprobs: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"task_id": self.task_id, "ending": self.ending, "tau2_termination": self.tau2_termination, "reward": self.reward,
                "stats": self.stats, "n_prompt_tokens": len(self.prompt_ids), "n_response_tokens": len(self.response_ids),
                "n_mask_tokens": int(sum(self.response_mask)), "messages": [m.model_dump() for m in self.messages],
                "reward_breakdown": getattr(self.reward_info, "reward_breakdown", None)}


class StreamError(RuntimeError):
    """The chat template did not extend the previous render (cannot keep one consistent token stream)."""


# --------------------------------------------------------------------------- setup
def ensure_tau2() -> None:
    """Same guards as tau2_ext/launch.py before tau2 is imported: TAU2_DATA_DIR set, outside the pinned clone, catalog pins, then the
    process patches (VPN / bill-id). Idempotent."""
    from telecom_boed import paths
    from telecom_boed.tau2_ext import launch

    launch._guard([], False)
    paths.assert_catalog_pins()
    from telecom_boed.env import tau2_patches

    tau2_patches.apply()


def test40_ids() -> frozenset:
    from telecom_boed import paths

    _, split = paths.telecom_catalog_paths()
    return frozenset(json.loads(split.read_text())["test"])


def load_task(task_id: str) -> Any:
    """tau2 `Task` for a telecom id (split 'full' as in the run configs). Refuses test-40 ids."""
    if task_id in test40_ids():
        raise RuntimeError(f"refusing test-40 task {task_id!r} in a training episode")
    ensure_tau2()
    from tau2.runner.helpers import get_tasks

    (task,) = get_tasks("telecom", task_split_name="full", task_ids=[task_id])
    return task


# --------------------------------------------------------------------------- hermes parsing (vLLM hermes tool parser, non-streaming)
_TOOL_RE = re.compile(r"<tool_call>(.*?)</tool_call>|<tool_call>(.*)", re.DOTALL)


def parse_hermes(text: str) -> tuple[Optional[str], list[dict]]:
    """(content, [{"name", "arguments": dict}]) as the vLLM `hermes` parser + litellm return it: no `<tool_call>` -> (text, []); else content =
    text before the first `<tool_call>` (None when empty). Any block that is not JSON with a `name` and dict `arguments` makes the WHOLE output
    plain text (vLLM falls back to content=model_output)."""
    if "<tool_call>" not in text:
        return text, []
    try:
        calls = []
        for closed, unclosed in _TOOL_RE.findall(text):
            obj = json.loads(closed or unclosed)
            name, args = obj["name"], obj["arguments"]
            if not isinstance(name, str) or not isinstance(args, dict):
                raise ValueError("bad tool call")
            calls.append({"name": name, "arguments": args})
        content = text[: text.find("<tool_call>")]
        return (content if content else None), calls
    except Exception:
        return text, []


# --------------------------------------------------------------------------- token stream
class TemplateStream:
    """One sequence per episode in the SFT layout (see module doc). `tok`: duck-typed tokenizer of learn/render.py."""

    def __init__(self, tok: Any, tools: Optional[list]):
        self.tok, self.tools = tok, tools
        self.prompt_ids: list[int] = []
        self.response_ids: list[int] = []
        self.response_mask: list[int] = []
        self.response_logprobs: list[float] = []  # sampled-token logprobs on mask-1 tokens (0.0 elsewhere / when the generator gave none)
        self._prev_full: Optional[str] = None
        self._started = False
        end = R.encode(tok, IM_END)
        if len(end) != 1:
            raise ValueError(f"{IM_END} must be one token, got {end}")
        self.im_end_id = end[0]

    def ids(self) -> list[int]:
        return self.prompt_ids + self.response_ids

    def _append(self, ids: list[int], m: int, logprobs: Optional[list[float]] = None) -> None:
        self.response_ids += ids
        self.response_mask += [m] * len(ids)
        self.response_logprobs += list(logprobs) if logprobs is not None and len(logprobs) == len(ids) else [0.0] * len(ids)

    def sync(self, messages: list[dict]) -> list[int]:
        """Extend the stream so it ends at the generation prefix of the decision with history `messages` (mask 0). Returns all ids."""
        prompt = R.render(self.tok, messages, self.tools, True)
        if not prompt.endswith(R.GEN):
            raise StreamError("prompt does not end with the non-thinking generation prefix")
        if not self._started:
            self.prompt_ids = R.encode(self.tok, prompt)
            self._started = True
            return self.ids()
        body = R._strip_think(prompt[: -len(R.GEN)])
        if self._prev_full is None or not body.startswith(self._prev_full):
            raise StreamError("render(messages) does not extend the previous turn's render (think blocks removed)")
        self._append(R.encode(self.tok, "\n" + body[len(self._prev_full):] + R.GEN), 0)
        return self.ids()

    def add_policy(self, messages_after: list[dict], token_ids: list[int], logprobs: Optional[list[float]] = None) -> None:
        """Append the policy's sampled ids (mask 1). A missing end token (length stop) is appended with mask 0. `messages_after` ends with
        the policy's message."""
        ids = list(token_ids)
        self._append(ids, 1, logprobs)
        if not ids or ids[-1] != self.im_end_id:
            self._append([self.im_end_id], 0)
        full = R.render(self.tok, messages_after, self.tools, False)
        if not full.endswith(R.EOT):
            raise StreamError("rendered assistant turn does not end with <|im_end|>\\n")
        self._prev_full = R._strip_think(full)


# --------------------------------------------------------------------------- runner
class _Runner:
    def __init__(self, task: Any, policy_generate: PolicyGenerate, user_generate: UserGenerate, tok: Any, cfg: EpisodeConfig):
        ensure_tau2()
        from tau2.runner.build import build_environment, build_user

        self.task, self.cfg = task, cfg
        self.policy_generate, self.user_generate = policy_generate, user_generate
        self.env = build_environment("telecom")
        self.user = build_user("user_simulator", self.env, task, llm="unused", llm_args={})
        self.agent_tools = [t.openai_schema for t in self.env.get_tools()]
        policy = self.env.get_policy()
        self.system = {"role": "system", "content": P.system_prompt(policy_with_guess(policy) if cfg.with_guess else policy)}
        self.user_tools = [t.openai_schema for t in self.user.tools] if self.user.tools else None
        self.stream = TemplateStream(tok, self.agent_tools) if tok is not None else None
        self.n_ids = 0
        self.t0 = time.perf_counter()
        # Orchestrator state
        self.trajectory: list = []
        self.agent_hist: list = []
        self.user_state: Any = None
        self.from_role = self.to_role = ""
        self.message: Any = None
        self.step_count = 0
        self.num_errors = 0
        self.done = False
        self.ending = ""
        self.stats = {"policy_turns": 0, "user_turns": 0, "agent_tool_calls": 0, "user_tool_calls": 0, "guess_ok": 0, "guess_missing": 0,
                      "guess_only": 0, "length_stops": 0, "transferred": False, "gen_s": 0.0}

    # -- helpers
    def _id(self) -> str:
        self.n_ids += 1
        return f"call_{self.n_ids}"

    def _tool_calls(self, calls: list[dict], requestor: str) -> Optional[list]:
        from tau2.data_model.message import ToolCall

        return [ToolCall(id=self._id(), name=c["name"], arguments=c["arguments"], requestor=requestor) for c in calls] or None

    def _hf(self, msgs: list) -> list[dict]:
        from tau2.utils.llm_utils import to_litellm_messages

        return capture.hf_messages(to_litellm_messages(msgs))

    def _stop(self, reason: str) -> None:
        self.done, self.ending = True, reason

    # -- orchestrator.initialize (:483-666) for a task without message_history
    def initialize(self) -> None:
        from tau2.data_model.message import AssistantMessage
        from tau2.orchestrator.orchestrator import DEFAULT_FIRST_AGENT_MESSAGE
        from tau2.utils.utils import get_now

        init = self.task.initial_state
        if init is not None and init.message_history:
            raise NotImplementedError("tasks with an initial message_history are not supported (no telecom task has one)")
        self.env.set_state(initialization_data=init.initialization_data if init is not None else None,
                           initialization_actions=init.initialization_actions if init is not None else None, message_history=[])
        self.user_state = self.user.get_init_state()
        first: AssistantMessage = copy.deepcopy(DEFAULT_FIRST_AGENT_MESSAGE)
        first.timestamp = get_now()
        self.agent_hist = [first]
        self.trajectory = [first]
        self.message, self.from_role, self.to_role = first, "agent", "user"
        self.env.sync_tools()

    # -- one step (:819-896)
    async def step(self) -> None:
        from tau2.data_model.message import MultiToolMessage

        fr, to = self.from_role, self.to_role
        if fr in ("agent", "env") and to == "user":
            await self._step_user()
        elif fr in ("user", "env") and to == "agent":
            await self._step_agent()
        elif fr in ("agent", "user") and to == "env":
            if not self.message.is_tool_call():
                raise ValueError("Agent or User should send tool call to environment")
            results = []
            for tc in self.message.tool_calls:
                r = self.env.get_response(tc)
                if r.error:
                    self.num_errors += 1
                results.append(r)
            self.trajectory.extend(results)
            self.message = MultiToolMessage(role="tool", tool_messages=results) if len(results) > 1 else results[0]
            self.to_role, self.from_role = fr, "env"
        else:
            raise ValueError(f"Invalid role combination. From role: {fr}, To role: {to}")
        self.step_count += 1
        self.env.sync_tools()


    async def _step_user(self) -> None:
        from tau2.data_model.message import MultiToolMessage, ToolMessage, UserMessage
        from tau2.user.user_simulator import UserSimulator
        from tau2.utils.llm_utils import to_litellm_messages

        message, state = self.message, self.user_state
        if isinstance(message, MultiToolMessage):  # UserSimulator._generate_next_message (user_simulator.py:225-231)
            state.messages.extend(message.tool_messages)
        elif isinstance(message, ToolMessage):
            state.messages.append(message)
        elif message.has_content() or message.is_tool_call():
            state.messages.append(message)
        msgs = to_litellm_messages(state.system_messages + state.flip_roles())
        t = time.perf_counter()
        gen = await self.user_generate(capture.hf_messages(msgs), self.user_tools)
        self.stats["gen_s"] += time.perf_counter() - t
        content, calls = parse_hermes(gen.text)
        user_msg = UserMessage(role="user", content=content, tool_calls=self._tool_calls(calls, "user"))
        state.messages.append(user_msg)
        self.stats["user_turns"] += 1
        self.stats["user_tool_calls"] += len(calls)
        if not (user_msg.has_content() or user_msg.is_tool_call()):  # tau2: ValueError in validate(); here a scored USER_ERROR
            self._stop("user_error")
            return
        if UserSimulator.is_stop(user_msg):
            self._stop("user_stop")
        self.trajectory.append(user_msg)
        self.message, self.from_role = user_msg, "user"
        self.to_role = "env" if user_msg.is_tool_call() else "agent"

    async def _step_agent(self) -> None:
        from tau2.data_model.message import AssistantMessage, MultiToolMessage

        from telecom_boed.tau2_ext.guess_agent import strip_guess

        cfg, message = self.cfg, self.message
        if isinstance(message, MultiToolMessage):  # LLMAgent._generate_next_message (llm_agent.py:121-126)
            self.agent_hist.extend(message.tool_messages)
        else:
            self.agent_hist.append(message)
        hf = [self.system] + self._hf(self.agent_hist)
        max_tokens = cfg.policy_max_tokens
        prompt_ids: list[int] = []
        if self.stream is not None:
            try:
                prompt_ids = self.stream.sync(hf)
            except StreamError:
                self._stop("stream_error")
                return
            if cfg.response_budget is not None:
                left = cfg.response_budget - len(self.stream.response_ids)
                if left < 2:
                    self._stop("token_budget")
                    return
                max_tokens = left if max_tokens is None else min(max_tokens, left)
        t = time.perf_counter()
        gen = await self.policy_generate(prompt_ids, hf, self.agent_tools, max_tokens)
        self.stats["gen_s"] += time.perf_counter() - t
        self.stats["policy_turns"] += 1
        if gen.finish_reason == "length":
            self.stats["length_stops"] += 1
        content, calls = parse_hermes(gen.text)
        raw = AssistantMessage(role="assistant", content=content, tool_calls=self._tool_calls(calls, "assistant"))
        self.agent_hist.append(raw)  # the policy's own history keeps the RAW message (guess included), like BoedGuessAgent
        out = raw
        if cfg.with_guess:
            out, info = strip_guess(raw)
            self.stats["guess_ok" if info["guess_ok"] else "guess_missing"] += 1
            self.stats["guess_only"] += int(bool(info.get("guess_only")))
        if self.stream is not None:
            ids = gen.token_ids if gen.token_ids is not None else R.encode(self.stream.tok, gen.text + IM_END)
            try:
                self.stream.add_policy([self.system] + self._hf(self.agent_hist), ids, gen.extra.get("log_probs"))
            except StreamError:
                self._stop("stream_error")
                return
        self.stats["agent_tool_calls"] += len(calls)
        if any(c["name"] == TRANSFER_TOOL for c in calls):
            self.stats["transferred"] = True
        if not (out.has_content() or out.is_tool_call()):  # tau2: ValueError in validate(); here a scored AGENT_ERROR
            self._stop("agent_error")
            return
        self.trajectory.append(out)
        self.message, self.from_role = out, "agent"
        self.to_role = "env" if out.is_tool_call() else "user"

    # -- orchestrator._check_termination (:734-750); our own endings are never overwritten
    def check_termination(self) -> None:
        if self.ending in ("agent_error", "user_error", "token_budget", "stream_error") or self.to_role == "env":
            return
        if self.step_count >= self.cfg.max_steps:
            self._stop("max_steps")
        if self.num_errors >= self.cfg.max_errors:
            self._stop("too_many_errors")

    # -- orchestrator._finalize + runner/simulation.run_simulation
    async def finalize(self) -> EpisodeResult:
        from tau2.data_model.simulation import SimulationRun, TerminationReason as TR
        from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
        from tau2.orchestrator.modes import CommunicationMode
        from tau2.utils.utils import get_now

        tmap = {"user_stop": TR.USER_STOP, "agent_stop": TR.AGENT_STOP, "max_steps": TR.MAX_STEPS, "too_many_errors": TR.TOO_MANY_ERRORS,
                "agent_error": TR.AGENT_ERROR, "user_error": TR.USER_ERROR, "token_budget": TR.MAX_STEPS, "stream_error": TR.AGENT_ERROR}
        msgs = []
        for i, m in enumerate(self.trajectory):
            m = copy.deepcopy(m)
            m.turn_idx = i
            msgs.append(m)
        now = get_now()
        sim = SimulationRun(id=str(uuid.uuid4()), task_id=self.task.id, start_time=now, end_time=now, duration=time.perf_counter() - self.t0,
                            termination_reason=tmap[self.ending], messages=msgs, seed=self.cfg.seed, mode=CommunicationMode.HALF_DUPLEX.value)
        reward, info = 0.0, None
        try:
            info = await asyncio.to_thread(evaluate_simulation, simulation=sim, task=self.task, evaluation_type=EvaluationType.ALL,
                                           solo_mode=False, domain="telecom", mode=CommunicationMode.HALF_DUPLEX, env_kwargs=None)
            reward = float(info.reward)
        except Exception as e:  # a trainer needs a scored episode; tests assert this key is absent
            self.stats["eval_error"] = f"{type(e).__name__}: {e}"[:300]
        st = self.stream
        self.stats.update(ending=self.ending, steps=self.step_count, n_messages=len(msgs), tool_errors=self.num_errors)
        return EpisodeResult(task_id=self.task.id, messages=msgs, ending=self.ending, tau2_termination=tmap[self.ending].value, reward=reward,
                             reward_info=info, prompt_ids=st.prompt_ids if st else [], response_ids=st.response_ids if st else [],
                             response_mask=st.response_mask if st else [], stats=self.stats, agent_history=self.agent_hist,
                             response_logprobs=st.response_logprobs if st else [])


async def run_episode(task: Any, policy_generate: PolicyGenerate, user_generate: UserGenerate, tok: Any = None,
                      cfg: Optional[EpisodeConfig] = None) -> EpisodeResult:
    """Run one episode. `task`: tau2 Task or a telecom task id. `tok`: tokenizer for the token stream (None = no stream)."""
    if isinstance(task, str):
        task = load_task(task)
    r = _Runner(task, policy_generate, user_generate, tok, cfg or EpisodeConfig())
    r.initialize()
    while not r.done:
        await r.step()
        r.check_termination()
    return await r.finalize()
