"""[telecom_boed] S0 C3: `boed-guess` = boed-plain (shadow Bayes-filter sidecar) + an explicit per-turn fault guess in the model's output.

The domain policy gets GUESS_INSTRUCTION appended (learn/guess.policy_with_guess, the same string the SFT data builder uses). The model
writes `<guess>...</guess>` before every reply or tool call.
- The agent's own history (`state.messages`) keeps the RAW message with the guess, so later prompts contain past guesses exactly as in training.
- The message RETURNED to tau2 is a copy without the guess block (content None when nothing is left and there are tool calls). When nothing
  is left and there is no tool call (guess-only turn) the raw message is returned and the sidecar logs `guess_only: true`.
- Sidecar `parse` gets `guess` (dict | None), `guess_ok`, `raw_content`; the shadow parses/ingests the STRIPPED message.
reject_phone_tools / repair_invalid_user_tools stay OFF (refused here). DEPLOYABLE module: never reads the episode's task or user DB.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from tau2.data_model.message import AssistantMessage

from telecom_boed.learn.guess import _BLOCK, policy_with_guess, split_guess
from telecom_boed.tau2_ext import agents as _agents
from telecom_boed.tau2_ext.agents import BoedPlainAgent, _Episode

GUESS = "boed-guess"


def _clean(text: Optional[str]) -> str:
    """Remove every complete <guess>...</guess> block, then an unclosed `<guess>` up to the end of its line, then stray tags."""
    t = re.sub(r"<guess>.*?</guess>", "", text or "", flags=re.S)
    t = re.sub(r"<guess>[^\n]*\n?", "", t)
    return t.replace("</guess>", "").replace("<guess>", "").strip()


def strip_guess(msg: AssistantMessage) -> tuple[AssistantMessage, dict]:
    """(message without the guess block, info {guess, guess_ok, raw_content[, guess_only]}). Guess-only turn: the raw message is returned."""
    raw = msg.content
    guess, rest = split_guess(raw)
    info: dict = {"guess": guess, "guess_ok": guess is not None, "raw_content": raw}
    if _BLOCK.search(raw or "") is None and "guess>" not in (raw or ""):
        return msg, info  # no guess block or tag at all: nothing to strip
    rest = _clean(rest)  # review fix 2026-11-16: also drop extra blocks, unclosed `<guess>` lines and stray tags
    if not rest and not msg.tool_calls:
        info["guess_only"] = True
        return msg, info
    return msg.model_copy(update={"content": rest or None}), info


class BoedGuessAgent(BoedPlainAgent):
    """boed-plain whose prompt asks for a fault guess and whose emitted messages carry no guess."""

    def __init__(self, tools: list, domain_policy: str, llm: str, llm_args: Optional[dict] = None):
        super().__init__(tools=tools, domain_policy=policy_with_guess(domain_policy), llm=llm, llm_args=llm_args)
        st = self.boed_settings
        if st.reject_phone_tools or st.repair_invalid_user_tools:
            raise ValueError("boed-guess keeps reject_phone_tools / repair_invalid_user_tools OFF")

    def _shadow(self, ep: _Episode, message: Any, msg: AssistantMessage, llm_s: float, rep: Optional[dict] = None) -> None:
        stripped, info = strip_guess(msg)
        super()._shadow(ep, message, stripped, llm_s, {**(rep or {}), **info})

    def generate_next_message(self, message: Any, state: Any) -> tuple[AssistantMessage, Any]:
        raw, state = super().generate_next_message(message, state)  # state.messages[-1] is `raw` (with the guess); the shadow saw the stripped copy
        out, _ = strip_guess(raw)
        return out, state


FACTORIES = {GUESS: _agents._factory(BoedGuessAgent)}


def register(registry: Any = None) -> list[str]:
    """Register `boed-guess` (idempotent)."""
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
