"""[telecom_boed] PRIVILEGED `oracle-teacher-shadow` (S6 source F1). NOT deployable.

The oracle-teacher (rollout/oracle_agent.py) acts, unchanged. Beside it runs the DEPLOYABLE per-episode state (agents._Episode: Bayes
filter, parsers, sidecar), fed only with what tau2 shows an agent, exactly as boed-plain's shadow mode feeds it:

    incoming message -> ep.note_input (in_sha join key) -> ep.ingest (filter update)
    -> oracle emits its message
    -> to_candidate_info parses the emitted message into a CandidateAction (parse.emitted) -> ep.note_emitted (the filter learns the
       requested action) -> ep.record: one SidecarRecord per turn with parse.belief.fault_marginals, parse.in_sha, parse.emitted.

So learn/build_sft.py turns successful oracle episodes into SFT rows without changes: the guess line is the SHADOW FILTER's belief (what a
deployable agent could know at that turn), the action is the oracle's. The filter never sees the hidden task. Rows get source `oracle`.

Guards: train-safe tasks only and never under eval_final (register.ORACLE_AGENTS + check_oracle_allowed, and the oracle factory per task).
testing/leakage_scan forbids deployable modules from importing this module (oracle_ name rule).
"""
from __future__ import annotations

import time
from typing import Any, Optional

from pydantic import Field
from tau2.data_model.message import AssistantMessage

from telecom_boed.rollout.oracle_agent import OracleAgentState, OracleTeacherAgent
from telecom_boed.rollout.oracle_agent import _make as _oracle_make
from telecom_boed.tau2_ext.agents import _Episode, resolve_settings
from telecom_boed.tau2_ext.candidates import to_candidate_info
from telecom_boed.tau2_ext.register import BOED_KEY

NAME = "oracle-teacher-shadow"


class OracleShadowState(OracleAgentState):
    """OracleAgentState + the shadow episode (not serialised)."""
    boed: Any = Field(default=None, exclude=True)


class OracleShadowAgent(OracleTeacherAgent):
    """oracle-teacher whose turns are also logged by a deployable shadow filter (sidecar), for SFT rows."""

    def __init__(self, tools: list, domain_policy: str, task: Any, llm: Optional[str] = None, llm_args: Optional[dict] = None, **kw: Any):
        super().__init__(tools, domain_policy, task, llm, **kw)
        self.boed_settings, self._clean_args = resolve_settings(_shadow_args(llm_args))
        self._shadow_llm = llm or "none"
        self._last_ep: Optional[_Episode] = None

    def _new_episode(self) -> _Episode:
        return _Episode(self.boed_settings, self._shadow_llm, self._clean_args, self.domain_policy, tuple(t.name for t in self.tools))

    def get_init_state(self, message_history: Optional[list] = None) -> OracleShadowState:
        base = super().get_init_state(message_history)
        st = OracleShadowState.model_construct(system_messages=base.system_messages, messages=base.messages)
        st.oracle = base.oracle
        st.boed = self._last_ep = self._new_episode()
        return st

    def generate_next_message(self, message: Any, state: Any) -> tuple[AssistantMessage, Any]:
        ep = getattr(state, "boed", None)
        if ep is None:
            ep = self._last_ep = self._new_episode()
            try:
                state.boed = ep
            except Exception:
                pass
        parse: dict = {"error": [], "mode": "oracle_shadow"}
        tm = {"llm": 0.0, "filter": 0.0, "parse": 0.0, "score": 0.0}
        t = time.perf_counter()
        ep.note_input(message)
        if not ep.init_error:
            try:
                ep.ingest(message, parse, parse["error"])
            except Exception as e:
                parse["error"].append(f"ingest: {type(e).__name__}: {e}")
        tm["filter"] = time.perf_counter() - t
        msg, state = super().generate_next_message(message, state)  # the oracle acts; nothing below changes msg
        meta = dict(getattr(msg, "raw_data", None) or {})
        emitted = None
        try:
            t = time.perf_counter()
            emitted, einfo = to_candidate_info(msg, ep.parsers, 0, ep.tool_names)
            parse["emitted"] = einfo
            tm["parse"] = time.perf_counter() - t
        except Exception as e:
            parse["error"].append(f"parse_emitted: {type(e).__name__}: {e}")
        try:
            ep.note_emitted(msg, emitted)
        except Exception as e:
            parse["error"].append(f"note_emitted: {type(e).__name__}: {e}")
        if not parse["error"]:
            parse.pop("error")
        decision = {"mode": "oracle", "phase": meta.get("why") or meta.get("kind"), "oracle_step": meta.get("oracle_step"),
                    "reask": meta.get("reask")}
        ep.record(scores={}, decision=decision, parse=parse, timings=tm)
        return msg, state

    @property
    def records(self) -> list:
        return self._last_ep.records if self._last_ep is not None else []


def _shadow_args(llm_args: Optional[dict]) -> dict:
    """llm_args for the shadow filter: the launcher's `_boed` payload without `agent_kwargs`, which are the oracle's own knobs
    (max_reasks, ...) and not BoedSettings fields; boed_config and the run info stay."""
    la = dict(llm_args or {})
    if isinstance(la.get(BOED_KEY), dict):
        la[BOED_KEY] = {k: v for k, v in la[BOED_KEY].items() if k != "agent_kwargs"}
    return la


def _make(tools: list, domain_policy: str, llm: Optional[str] = None, llm_args: Optional[dict] = None, task: Any = None,
          **kwargs: Any) -> OracleShadowAgent:
    base = _oracle_make(tools, domain_policy, llm, llm_args, task, **kwargs)  # same agent_kwargs validation and train-safe refusal
    kw = dict(max_reasks=base.max_reasks, stop_after_close=base.stop_after_close, no_toggle_reask=base.no_toggle_reask,
              verify_payment=base.verify_payment, verify_permissions=base.verify_permissions)
    return OracleShadowAgent(tools, domain_policy, task, llm, llm_args=llm_args, **kw)


FACTORIES = {NAME: _make}


def register(registry: Any = None) -> list[str]:
    """Register `oracle-teacher-shadow` (idempotent)."""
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
