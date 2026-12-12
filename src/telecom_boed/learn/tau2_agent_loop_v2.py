"""[telecom_boed] tau2_agent_loop_v2 (agent name "tau2_telecom_v2"; tau2_agent_loop.py is unchanged and still registers "tau2_telecom").
Ruling: grader errors and stream errors are EXCLUDED, not scored 0. Differences from v1.run:
* uses tau2_episode_v2.run_episode_v2 (stats["excluded"] = stream_error | eval_error | "");
* an excluded episode is returned with response_mask all ZERO (no loss) - for stream_error v1 already did this; for eval_error v1 trained on reward 0.0;
  grpo_adv_v2 ("grpo_excl", algorithm.adv_estimator=grpo_excl) then drops every all-zero-mask sample from its group's mean/std;
* reward_extra_info gains eval_error / stream_error (0/1 floats) -> trainer metrics s5/eval_error, s5/stream_error (split_main_v5 trainer), and the episode dump
  row gets "excluded". With no errored episode the returned fields are the v1 values (plus the two extra keys).
Use with --config algorithm.adv_estimator=grpo_excl actor_rollout_ref.rollout.agent.default_agent_loop=tau2_telecom_v2 and agent_loops_tau2_v2.yaml."""
from __future__ import annotations

import time
from typing import Any

from telecom_boed.learn import tau2_agent_loop as T
from telecom_boed.learn.tau2_episode_v2 import run_episode_v2

AGENT_NAME_V2 = "tau2_telecom_v2"
EXTRA_KEYS_V2 = T.EXTRA_KEYS + ("eval_error", "stream_error")


def finalize_fields(res: Any, resp: list, mask: list, lps, want_lp: bool, pad_id):
    """(resp, mask, lps, flags) after the v2 exclusion rule. Pure: unit-tested without verl."""
    excl = res.stats.get("excluded", "")
    if excl:
        mask = [0] * len(mask)
    if not resp:
        resp, mask, lps = [pad_id if pad_id is not None else 0], [0], ([0.0] if want_lp else None)
    return resp, mask, lps, {"eval_error": float(excl == "eval_error"), "stream_error": float(excl == "stream_error")}


def dump_row(res: Any, wall_s: float, debug_score, uid, now: float) -> dict:
    """Episode dump row = v1 row + uid (the GRPO group id; a refilled group REUSES its uid with a new task_id), t_end (unix s; orders groups of one uid) and
    excluded (stream_error | eval_error | ''). scripts/s5_group_diversity_v2.py groups by it."""
    row = res.to_dict()
    row["wall_s"] = wall_s
    row["uid"] = None if uid is None else str(uid)
    row["t_end"] = now
    row["excluded"] = res.stats.get("excluded", "")
    if debug_score is not None:
        row["debug_reward"] = True
        row["debug_score"] = debug_score
    return row


@T.register(AGENT_NAME_V2)
class Tau2TelecomAgentLoopV2(T.Tau2TelecomAgentLoop):
    async def run(self, sampling_params: dict[str, Any], **kwargs: Any):
        task_id = T._task_id(kwargs)
        want_lp = bool(sampling_params.get("logprobs"))
        first = {"pending": True}

        async def policy(prompt_ids, messages, tools, max_tokens):
            if first.pop("pending", False) and len(prompt_ids) > self.prompt_length:
                raise RuntimeError(f"first decision prompt has {len(prompt_ids)} tokens > rollout.prompt_length={self.prompt_length}: "
                                   "raise data.max_prompt_length")
            return await self._policy_generate(sampling_params, prompt_ids, messages, tools, max_tokens)

        t0 = time.perf_counter()
        T._tmsg(f"run start task={task_id}")
        try:
            res = await run_episode_v2(task_id, policy, self._user_generate, tok=self.tokenizer, cfg=self.ep_cfg)
        except SystemExit as e:  # a guard refusal: SystemExit inside an asyncio task hangs the Ray loop
            raise RuntimeError(f"episode setup refused: {e}") from e
        T._tmsg(f"run end task={task_id} ending={res.ending} reward={res.reward} excluded={res.stats.get('excluded', '')} dt={time.perf_counter() - t0:.1f}s")
        cut = self.response_length
        resp, mask = list(res.response_ids[:cut]), list(res.response_mask[:cut])
        lps = list(res.response_logprobs[:cut]) if want_lp else None
        truncated = len(res.response_ids) > cut
        resp, mask, lps, flags = finalize_fields(res, resp, mask, lps, want_lp, getattr(self.tokenizer, "pad_token_id", None))
        st = res.stats
        n_guess = st["guess_ok"] + st["guess_missing"]
        info = {"tau2_reward": float(res.reward), "policy_turns": float(st["policy_turns"]), "user_turns": float(st["user_turns"]),
                "agent_tool_calls": float(st["agent_tool_calls"]), "tool_errors": float(st["tool_errors"]),
                "guess_ok_frac": float(st["guess_ok"] / n_guess) if n_guess else 0.0, "transferred": float(st["transferred"]),
                "n_response_tokens": float(len(resp)), "n_mask_tokens": float(sum(mask)), "truncated": float(truncated),
                "gen_s": float(st["gen_s"])}
        info.update({f"ended_{e}": float(res.ending == e) for e in T.ENDINGS})
        info.update(flags)
        assert tuple(info) == EXTRA_KEYS_V2, "reward_extra_info keys drifted (verl needs identical keys for every sample)"
        score = float(res.reward)
        if self.debug_reward and not st.get("excluded"):
            score = T.debug_reward_value(self.debug_reward, task_id)
        self._dump_v2(task_id, res, time.perf_counter() - t0, score if self.debug_reward else None, kwargs.get("uid"))
        return T.AgentLoopOutput(prompt_ids=list(res.prompt_ids), response_ids=resp, response_mask=mask, response_logprobs=lps,
                                 reward_score=score, num_turns=len(res.messages),
                                 metrics=T.AgentLoopMetrics(generate_sequences=float(st["gen_s"])), extra_fields={"reward_extra_info": info})

    def _dump_v2(self, task_id: str, res: Any, wall_s: float, debug_score, uid) -> None:
        if not self.episode_dir:
            return
        try:
            import json
            import os
            os.makedirs(self.episode_dir, exist_ok=True)
            row = dump_row(res, wall_s, debug_score, uid, time.time())
            with open(os.path.join(self.episode_dir, f"episodes_{os.getpid()}.jsonl"), "a") as f:
                f.write(json.dumps(row, default=str) + "\n")
        except Exception:  # a dump problem must never kill a rollout
            pass
