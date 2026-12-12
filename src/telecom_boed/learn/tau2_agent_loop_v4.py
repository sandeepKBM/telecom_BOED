"""[telecom_boed] tau2_agent_loop_v4: Tau2TelecomAgentLoopV2 plus one guard for an episode in which the policy never acted.

Bug (local smokes 1546578 and 1546743, 2 of 4 runs, both at step 3): the customer simulator (temperature 0.7) ended its FIRST message with
###STOP###, so tau2 stopped with ending=user_stop before the first policy turn. The episode then has no prompt tokens (the first decision
prompt is built only when the policy is called) and v2 returned AgentLoopOutput(prompt_ids=[]). verl's no_padding_2_padding
(verl/workers/utils/padding.py:130) asserts prompt_len > 0, and the whole run stopped in compute_old_log_prob.

Fix: such an output gets prompt_ids=[pad_id] and an all-zero response_mask. v2 already gives it response [pad_id] with mask [0], so
grpo_adv_v2 / grpo_excl_flat treat it as excluded (response_mask.sum == 0): no loss, and not in its group's mean/std. Every other
episode is returned unchanged. One `[s5empty]` line per fixed episode.
Like tau2_agent_loop_v3, this module re-points BOTH agent names at the new class after the older modules' own @register ran.
"""
from typing import Any

from telecom_boed.learn import tau2_agent_loop as T
from telecom_boed.learn.tau2_agent_loop_v3 import AGENT_NAME_V1, AGENT_NAME_V2, Tau2TelecomAgentLoopV2


def fix_empty_prompt(prompt_ids: list, response_ids: list, response_mask: list, pad_id) -> tuple[list, list, list, bool]:
    """Pure. (prompt_ids, response_ids, response_mask, fixed). Non-empty prompts come back unchanged."""
    if prompt_ids:
        return prompt_ids, response_ids, response_mask, False
    pad = 0 if pad_id is None else pad_id
    resp = list(response_ids) or [pad]
    return [pad], resp, [0] * len(resp), True


class Tau2TelecomAgentLoopV4(Tau2TelecomAgentLoopV2):
    async def run(self, sampling_params: dict[str, Any], **kwargs: Any):
        out = await super().run(sampling_params, **kwargs)
        p, r, m, fixed = fix_empty_prompt(list(out.prompt_ids), list(out.response_ids), list(out.response_mask),
                                          getattr(self.tokenizer, "pad_token_id", None))
        if fixed:
            out.prompt_ids, out.response_ids, out.response_mask = p, r, m
            if out.response_logprobs is not None:
                out.response_logprobs = [0.0] * len(r)
            T._tmsg(f"[s5empty] task={T._task_id(kwargs)} policy never acted (customer stopped first); prompt set to [pad], mask 0 (excluded)")
        return out


T.register(AGENT_NAME_V1)(Tau2TelecomAgentLoopV4)
T.register(AGENT_NAME_V2)(Tau2TelecomAgentLoopV4)

__all__ = ["Tau2TelecomAgentLoopV4", "fix_empty_prompt", "AGENT_NAME_V1", "AGENT_NAME_V2"]
