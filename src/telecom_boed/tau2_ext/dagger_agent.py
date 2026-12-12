"""[telecom_boed] S4 D1: `boed-guess-dagger` = boed-guess (the student) + a SHADOW TEACHER that labels every student turn. Not in
testing.leakage_scan.DEPLOYABLE_MODULES (same pattern as guess_agent: that tuple's size is asserted by tests); tests/test_dagger.py runs
check_deployable on this module instead. It never reads the episode's task or user DB: the teacher state comes from agent-visible messages.

The student's decisions do not change (logging only). Per episode a TeacherShadow keeps a boed-script `_Script` that tracks the STUDENT's
history (its backend calls, the tool results, the user texts). Before the student's turn is recorded (after the shadow Bayes filter ingested
the incoming message, before the student's action is noted), it asks the teacher's own code, `BoedScriptAgent._next`, what the teacher
would emit, on a DEEP COPY of the `_Script` and with a second controller (teacher scorer/override/budget; scorer state fed with the
student's actions). The label lands in the sidecar record as `parse.teacher` = {phase, kind: text|tool, content | tool+arguments, chosen, err}.
Nothing in belief_script.py is changed or forked: `_next` is called as is, so the teacher's behaviour cannot drift from the label.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any, Optional

from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolMessage, UserMessage

from telecom_boed.contracts import DecisionKind
from telecom_boed.tau2_ext import agents as _agents
from telecom_boed.tau2_ext.agents import BoedAgentState, _Episode, cand_dict
from telecom_boed.tau2_ext.belief_script import TRANSFER_TOOL, BoedScriptAgent, _Script, note_checks
from telecom_boed.tau2_ext.guess_agent import BoedGuessAgent

DAGGER = "boed-guess-dagger"
_STUB = BoedScriptAgent.__new__(BoedScriptAgent)  # `_next` only uses self's stateless helpers (_lookup_step, candidates, _emit)


class _TeacherView:
    """What `_next` reads from an episode: belief, init_error, st, cfg, and a controller owned by the teacher (separate from the shadow's)."""

    def __init__(self, ep: _Episode):
        self._ep = ep
        self.ctrl = None
        self.st, self.cfg, self.flt = ep.st, ep.cfg, ep.flt

    @property
    def belief(self) -> Any:
        return self._ep.belief

    @property
    def init_error(self) -> Optional[str]:
        return self._ep.init_error

    def controller(self, override: str) -> Any:
        return _Episode.controller(self, override)  # same construction as the teacher's episode


class TeacherShadow:
    """Teacher state that follows another agent's (the student's) history. observe(incoming) -> label(ep) -> emitted(msg, cand), every turn."""

    def __init__(self, track_claims: bool = False) -> None:
        # track_claims: a CLAIM_RESOLVED action sets sc.closed like the teacher's _emit (only the teacher-parity test uses it: a student that
        # claims and is contradicted by the user must not be labelled GOODBYE).
        self.track_claims = track_claims
        self._asked_phone = False
        self.sc = _Script()
        self.users: list[UserMessage] = []
        self.view: Optional[_TeacherView] = None

    def observe(self, message: Any) -> None:
        for m in (message.tool_messages if isinstance(message, MultiToolMessage) else [message]):
            if isinstance(m, UserMessage):
                self.users.append(m)
            elif isinstance(m, ToolMessage) and m.requestor == "assistant" and self.sc.awaiting:
                try:
                    BoedScriptAgent._read_tool(self.sc, m, {})
                except Exception:
                    self.sc.awaiting = None

    def label(self, ep: _Episode) -> dict:
        if self.view is None:
            self.view = _TeacherView(ep)
        sc = copy.deepcopy(self.sc)
        parse: dict = {"error": []}
        decision: dict = {}
        try:
            msg, cand = BoedScriptAgent._next(_STUB, self.view, sc, SimpleNamespace(messages=list(self.users)), parse, {}, {}, decision)
        except Exception as e:
            return {"phase": None, "kind": None, "err": f"{type(e).__name__}: {e}"}
        if decision.get("phase") in ("boed", "cap"):
            self.sc.decisions = sc.decisions  # counts the student's turns after the lookups
        self.sc.lookups_done = sc.lookups_done  # sticky in the teacher too
        self._asked_phone = decision.get("phase") == "lookup" and decision.get("step") == "ask"
        out: dict = {"phase": decision.get("phase") or ("post_transfer" if sc.transferred and not msg.tool_calls else None)}
        if msg.tool_calls:
            tc = msg.tool_calls[0]
            out.update(kind="tool", tool=tc.name, arguments=dict(tc.arguments or {}), content=None)
        else:
            out.update(kind="text", content=msg.content or "")
        ch = decision.get("chosen") or (cand_dict(cand) if cand is not None else None)
        out["chosen"] = ch
        out["err"] = "; ".join(map(str, parse["error"])) or None
        return out

    def emitted(self, msg: AssistantMessage, cand: Any) -> None:
        sc = self.sc
        if self._asked_phone and not msg.tool_calls:
            sc.phone_asks += 1  # the teacher would have asked here; it asks at most MAX_PHONE_ASKS times
        self._asked_phone = False
        note_checks(sc, cand)  # same bookkeeping as the teacher's _emit (only read when script.skip_repeat_checks is on)
        if self.track_claims and cand is not None and cand.kind == DecisionKind.CLAIM_RESOLVED:
            sc.closed = True
        for tc in msg.tool_calls or []:
            args = tc.arguments or {}
            if tc.name == TRANSFER_TOOL:
                sc.transferred = True
                continue
            sc.awaiting = tc.name
            if tc.name == "get_customer_by_phone" and args.get("phone_number"):
                sc.tried.add(args["phone_number"])
                sc.phone = args["phone_number"]
            elif tc.name == "get_details_by_id" and args.get("id") in sc.line_queue:
                sc.line_queue.remove(args["id"])
        v = self.view
        if cand is not None and v is not None and v.ctrl is not None and hasattr(v.ctrl.scorer, "mark_done"):
            v.ctrl.scorer.mark_done(cand)  # same bookkeeping as _Episode.note_emitted, fed with the student's action


class _DaggerEpisode(_Episode):
    def __init__(self, *a: Any, **k: Any):
        super().__init__(*a, **k)
        self.teacher = TeacherShadow()
        self._tlabel: Optional[dict] = None

    def ingest(self, message: Any, info: dict, errors: list) -> None:
        try:
            self.teacher.observe(message)
        except Exception as e:
            errors.append(f"teacher_observe: {type(e).__name__}: {e}")
        super().ingest(message, info, errors)

    def note_emitted(self, msg: AssistantMessage, cand: Any) -> None:
        try:
            self._tlabel = self.teacher.label(self)
        except Exception as e:
            self._tlabel = {"phase": None, "kind": None, "err": f"{type(e).__name__}: {e}"}
        super().note_emitted(msg, cand)
        try:
            self.teacher.emitted(msg, cand)
        except Exception:
            pass

    def record(self, *, scores: dict, decision: dict, parse: dict, timings: dict) -> Any:
        if self._tlabel is not None:
            parse = {**parse, "teacher": self._tlabel}
            self._tlabel = None
        return super().record(scores=scores, decision=decision, parse=parse, timings=timings)


class BoedGuessDaggerAgent(BoedGuessAgent):
    """boed-guess whose sidecar also carries the shadow teacher's label of every turn (`parse.teacher`)."""

    def _new_episode(self) -> _DaggerEpisode:
        return _DaggerEpisode(self.boed_settings, self.llm, self.llm_args, self.domain_policy, tuple(t.name for t in self.tools))

    def get_init_state(self, message_history: Optional[list] = None) -> BoedAgentState:
        st = super().get_init_state(message_history)
        st.boed = self._last_ep = self._new_episode()
        return st

    def _episode(self, state: Any) -> _Episode:
        ep = getattr(state, "boed", None)
        if ep is None:
            ep = self._new_episode()
            try:
                state.boed = ep
            except Exception:
                pass
        return ep


FACTORIES = {DAGGER: _agents._factory(BoedGuessDaggerAgent)}


def register(registry: Any = None) -> list[str]:
    """Register `boed-guess-dagger` (idempotent)."""
    if registry is None:
        from tau2.registry import registry
    names: list[str] = []
    for name, fac in FACTORIES.items():
        try:
            registry.register_agent_factory(fac, name)
        except ValueError:
            if registry.get_agent_factory(name) is not fac:
                raise
        names.append(name)
    return names
