"""[telecom_boed] tau2_episode_v2: tau2_episode with an explicit `excluded` verdict per episode (tau2_episode.py is unchanged).
v1 turned a grader exception into reward 0.0 (+ stats["eval_error"]) and let a stream_error episode keep its (partial) reward; both then looked like a
real failure to GRPO. v2 marks them: stats["excluded"] = "stream_error" | "eval_error" | "" (stream_error wins when both). The episode's own
reward is still 0.0 for an eval_error (a number is needed) but callers must drop it from group statistics and the loss (see tau2_agent_loop_v2 and
grpo_adv_v2). With no error the result is identical to v1 (same fields; stats gains only "excluded": "" and "eval_error" stays absent)."""
from __future__ import annotations

from typing import Any, Optional

from telecom_boed.learn import tau2_episode as E
from telecom_boed.learn.tau2_episode import EpisodeConfig, EpisodeResult

EXCLUDE_REASONS = ("stream_error", "eval_error")


def excluded_reason(ending: str, stats: dict) -> str:
    if ending == "stream_error":
        return "stream_error"
    if stats.get("eval_error"):
        return "eval_error"
    return ""


class _RunnerV2(E._Runner):
    async def finalize(self) -> EpisodeResult:
        res = await super().finalize()  # v1 grading; a grader exception is already caught there (reward 0.0, stats["eval_error"])
        res.stats["excluded"] = excluded_reason(res.ending, res.stats)
        return res


async def run_episode_v2(task: Any, policy_generate, user_generate, tok: Any = None, cfg: Optional[EpisodeConfig] = None) -> EpisodeResult:
    if isinstance(task, str):
        task = E.load_task(task)
    r = _RunnerV2(task, policy_generate, user_generate, tok, cfg or EpisodeConfig())
    r.initialize()
    while not r.done:
        await r.step()
        r.check_termination()
    return await r.finalize()
