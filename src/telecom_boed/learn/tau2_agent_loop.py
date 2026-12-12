"""[telecom_boed] S5 G1: verl agent loop `tau2_telecom` (thin wrapper around learn/tau2_episode.run_episode). Targets verl v0.9.1 (1876b06d).

One call of `run()` = one tau2 telecom episode = one GRPO sample:
  * policy turns: `server_manager.generate(prompt_ids=<running token stream>, sampling_params)`; the LoRA adapter is ON (default `use_lora=True`).
  * user-simulator turns: the chat template of the user messages is rendered here and sent with `use_lora=False` (our patch
    patches/verl/per_request_lora.patch; the flag is forwarded to the vLLM server only when False) with temperature 0, non-thinking, like
    the eval runs (configs/runs/s3_sft_guess_dev20.yaml: user_llm temperature 0.0, enable_thinking false).
  * returns AgentLoopOutput(prompt_ids = first decision prompt, response_ids = everything after it, response_mask = 1 on policy-sampled ids,
    reward_score = tau2 final reward). verl then puts the reward on the last response token (agent_loop.py:1093-1099) and uses it as the score.
Verl API points used (clone /common/users/ss5772/external/verl, all line numbers v0.9.1):
  AgentLoopBase (agent_loop.py:210-246, ctor kwargs trainer_config/server_manager/tokenizer/processor/dataset_cls/data_config/hf_model_type/**kw;
  abstract `run(sampling_params, **kwargs)` :449); `register` :470; AgentLoopOutput :88-115 (metrics REQUIRED); loop instantiated per sample
  with hydra `_target_` from `rollout.agent.agent_loop_config_path` (:534-539, :682-693); kwargs of run() = dataset row fields incl. `raw_prompt`
  (needed by :730), `extra_info`, `reward_model`, `data_source`, `index`; LLMServerClient.generate(request_id, *, prompt_ids, sampling_params,
  **kwargs) -> TokenOutput(token_ids, log_probs, stop_reason) (llm_server.py:99-163, workers/rollout/replica.py:39-51); `reward_extra_info` in
  output.extra_fields becomes non_tensor_batch columns (:1107-1111) and `reward_extra_keys` (all samples must share the keys).
Import rule: verl is imported only if installed (importlib find_spec), so the module imports and its logic is testable on CPU without verl;
a stub base class / output / `register` stand in then (the stub `AgentLoopOutput` is a plain dataclass with the same field names).
"""
from __future__ import annotations

import importlib.util
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional
from uuid import uuid4

_TRACE = os.environ.get("S5_TRACE") == "1"  # one stderr line per generate call (debug smokes; off by default)


def _tmsg(msg: str) -> None:
    if _TRACE:
        import sys
        print(f"[s5trace] pid={os.getpid()} {msg}", file=sys.stderr, flush=True)


def _trace(kind: str, n_prompt: int, t0: float, n_out: int) -> None:
    if _TRACE:
        import sys
        print(f"[s5trace] pid={os.getpid()} {kind} prompt={n_prompt} out={n_out} dt={time.perf_counter() - t0:.2f}s", file=sys.stderr, flush=True)


def _wd_dump_tasks() -> None:  # runs on the event loop (scheduled by the watchdog thread)
    import asyncio
    import sys
    for t in asyncio.all_tasks():
        st = t.get_stack(limit=20)
        fr = " > ".join(f"{f.f_code.co_name}@{os.path.basename(f.f_code.co_filename)}:{f.f_lineno}" for f in st)
        print(f"[s5wd] pid={os.getpid()} task={t.get_name()} {fr}", file=sys.stderr, flush=True)


_WD_LOOPS: list = []


def _wd_loop(period: float) -> None:
    import asyncio
    import faulthandler
    import gc
    import sys
    while True:
        time.sleep(period)
        print(f"[s5wd] pid={os.getpid()} faulthandler dump", file=sys.stderr, flush=True)
        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        loops = [o for o in gc.get_objects() if isinstance(o, asyncio.AbstractEventLoop) and o.is_running()]
        loops += [lp for lp in _WD_LOOPS if lp not in loops]  # loops seen inside run() (gc misses C-level loops such as uvloop)
        print(f"[s5wd] pid={os.getpid()} running_loops={len(loops)}", file=sys.stderr, flush=True)
        for lp in loops:
            lp.call_soon_threadsafe(_wd_dump_tasks)


if _TRACE and float(os.environ.get("S5_WD_PERIOD", "0") or 0) > 0:  # debug watchdog: thread + task stacks every S5_WD_PERIOD s
    import threading

    threading.Thread(target=_wd_loop, args=(float(os.environ["S5_WD_PERIOD"]),), daemon=True, name="s5wd").start()

from telecom_boed.learn import render as R
from telecom_boed.learn.tau2_episode import ENDINGS, EpisodeConfig, Generation, run_episode

AGENT_NAME = "tau2_telecom"
EXTRA_KEYS = ("tau2_reward", "policy_turns", "user_turns", "agent_tool_calls", "tool_errors", "guess_ok_frac", "transferred",
              "n_response_tokens", "n_mask_tokens", "truncated", "gen_s") + tuple(f"ended_{e}" for e in ENDINGS)

if importlib.util.find_spec("verl") is not None:  # real verl: any import error here is a real error and must surface
    from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopMetrics, AgentLoopOutput, register  # noqa: E402

    HAVE_VERL = True
else:  # CPU stubs with the same surface the loop uses
    HAVE_VERL = False

    @dataclass
    class AgentLoopMetrics:  # type: ignore[no-redef]
        generate_sequences: float = 0.0
        tool_calls: float = 0.0
        compute_score: float = 0.0
        num_preempted: int = -1

    @dataclass
    class AgentLoopOutput:  # type: ignore[no-redef]
        prompt_ids: list
        response_ids: list
        response_mask: list
        metrics: Any
        response_logprobs: Optional[list] = None
        reward_score: Optional[float] = None
        num_turns: int = 0
        extra_fields: dict = field(default_factory=dict)

    class AgentLoopBase:  # type: ignore[no-redef]
        def __init__(self, trainer_config: Any = None, server_manager: Any = None, tokenizer: Any = None, processor: Any = None,
                     dataset_cls: Any = None, data_config: Any = None, hf_model_type: Optional[str] = None, **kwargs: Any):
            self.config = getattr(trainer_config, "config", trainer_config)
            self.rollout_config = self.config.actor_rollout_ref.rollout
            self.server_manager, self.tokenizer, self.processor = server_manager, tokenizer, processor

    def register(name: str):  # type: ignore[no-redef]
        return lambda cls: cls


def _section(config: Any, key: str) -> dict:
    """`telecom_s5` block of the trainer config as a plain dict (works for DictConfig, dict and namespaces; {} if absent)."""
    sec = config.get(key) if hasattr(config, "get") else getattr(config, key, None)
    if sec is None:
        return {}
    if hasattr(sec, "items"):
        return {k: sec[k] for k in sec.keys()}
    return dict(sec)


def _task_id(kwargs: dict) -> str:
    info = kwargs.get("extra_info") or {}
    tid = info.get("task_id") if hasattr(info, "get") else None
    if not tid:  # fall back to the placeholder prompt (dataset builder writes the task id as the single user message)
        raw = kwargs.get("raw_prompt") or []
        tid = raw[0]["content"] if raw else None
    if not tid or not isinstance(tid, str):
        raise ValueError("tau2_telecom: no task_id in extra_info / raw_prompt")
    return tid


_DEBUG_COUNT: dict = {}


def _experiment_name(cfg: Any) -> str:
    tr = _section(cfg, "trainer")
    return str(tr.get("experiment_name", "") or "")


def debug_reward_mode(experiment_name: str) -> Optional[str]:
    """S5_DEBUG_REWARD (smoke only): 'alt' = 0/1 alternating per agent-loop process (verl gives each worker a contiguous block,
    so each group of N gets both values); 'rand' = seeded coin per sample (some groups all-equal, for the group filter).
    Refused unless the run's trainer.experiment_name starts with 'local_smoke' (the GRPO reward is never replaced in real runs)."""
    mode = os.environ.get("S5_DEBUG_REWARD", "").strip()
    if not mode:
        return None
    if mode not in ("alt", "rand"):
        raise ValueError(f"S5_DEBUG_REWARD={mode!r}: use 'alt' or 'rand'")
    if not experiment_name.startswith("local_smoke"):
        raise RuntimeError(f"S5_DEBUG_REWARD refused: experiment_name {experiment_name!r} is not a local_smoke run")
    return mode


def debug_reward_value(mode: str, task_id: str) -> float:
    n = _DEBUG_COUNT[task_id] = _DEBUG_COUNT.get(task_id, -1) + 1
    if mode == "alt":
        return float(n % 2)
    import hashlib
    return float(int(hashlib.md5(f"{os.getpid()}:{task_id}:{n}".encode()).hexdigest(), 16) % 2)


@register(AGENT_NAME)
class Tau2TelecomAgentLoop(AgentLoopBase):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        s5 = _section(self.config, "telecom_s5")
        self.prompt_length = int(self.rollout_config.prompt_length)
        self.response_length = int(self.rollout_config.response_length)
        self.ep_cfg = EpisodeConfig(max_steps=int(s5.get("max_steps", 200)), max_errors=int(s5.get("max_errors", 10)),
                                    with_guess=bool(s5.get("with_guess", True)), policy_max_tokens=int(s5.get("policy_max_tokens", 1024)),
                                    response_budget=self.response_length)
        self.user_max_tokens = int(s5.get("user_max_tokens", 1024))
        self.user_temperature = float(s5.get("user_temperature", 0.0))  # customer sim; 0.0 = the eval runs
        self.debug_reward = debug_reward_mode(_experiment_name(self.config))
        self.episode_dir = s5.get("episode_dir") or os.environ.get("S5_EPISODE_DIR") or None

    # ------------------------------------------------------------------ generators handed to the pure runner
    async def _policy_generate(self, sampling_params: dict, prompt_ids: list[int], messages: list[dict], tools: list[dict],
                               max_tokens: Optional[int]) -> Generation:
        if len(prompt_ids) > self.prompt_length + self.response_length:
            raise RuntimeError("episode exceeded prompt_length + response_length")
        sp = dict(sampling_params)
        if max_tokens is not None:
            sp["max_tokens"] = int(max_tokens)
        t0 = time.perf_counter()
        _tmsg(f"policy send prompt={len(prompt_ids)}")
        out = await self.server_manager.generate(request_id=uuid4().hex, prompt_ids=prompt_ids, sampling_params=sp)  # adapter ON
        ids = list(out.token_ids)
        _trace("policy", len(prompt_ids), t0, len(ids))
        end = self._im_end()
        return Generation(text=self.tokenizer.decode(ids, skip_special_tokens=True), token_ids=ids,
                          finish_reason="stop" if ids and ids[-1] == end else "length", extra={"log_probs": out.log_probs})

    async def _user_generate(self, messages: list[dict], tools: Optional[list[dict]]) -> Generation:
        ids = R.encode(self.tokenizer, R.render(self.tokenizer, messages, tools, True))
        sp = {"temperature": self.user_temperature, "top_p": 1.0, "top_k": -1, "max_tokens": self.user_max_tokens, "logprobs": False, "repetition_penalty": 1.0}
        t0 = time.perf_counter()
        _tmsg(f"user send prompt={len(ids)}")
        out = await self.server_manager.generate(request_id=uuid4().hex, prompt_ids=ids, sampling_params=sp, use_lora=False)  # base model
        tids = list(out.token_ids)
        _trace("user", len(ids), t0, len(tids))
        return Generation(text=self.tokenizer.decode(tids, skip_special_tokens=True), token_ids=tids,
                          finish_reason="stop" if tids and tids[-1] == self._im_end() else "length")

    def _im_end(self) -> int:
        if not hasattr(self, "_im_end_id"):
            self._im_end_id = R.encode(self.tokenizer, "<|im_end|>")[0]
        return self._im_end_id

    # ------------------------------------------------------------------ verl entry
    async def run(self, sampling_params: dict[str, Any], **kwargs: Any) -> AgentLoopOutput:
        task_id = _task_id(kwargs)
        want_lp = bool(sampling_params.get("logprobs"))

        first = {"pending": True}

        async def policy(prompt_ids, messages, tools, max_tokens):
            if first.pop("pending", False) and len(prompt_ids) > self.prompt_length:  # fail fast: verl cannot pad a longer prompt
                raise RuntimeError(f"first decision prompt has {len(prompt_ids)} tokens > rollout.prompt_length={self.prompt_length}: "
                                   "raise data.max_prompt_length")
            return await self._policy_generate(sampling_params, prompt_ids, messages, tools, max_tokens)

        t0 = time.perf_counter()
        _tmsg(f"run start task={task_id}")
        if _TRACE:
            import asyncio

            lp = asyncio.get_running_loop()
            if lp not in _WD_LOOPS:
                _WD_LOOPS.append(lp)
                _tmsg(f"loop type={type(lp).__module__}.{type(lp).__name__}")
        try:
            res = await run_episode(task_id, policy, self._user_generate, tok=self.tokenizer, cfg=self.ep_cfg)
        except BaseException as e:
            if _TRACE:
                import traceback

                _tmsg(f"run raised task={task_id} {type(e).__name__}: {e}\n" + traceback.format_exc())
            if isinstance(e, SystemExit):  # a guard refusal: SystemExit inside an asyncio task hangs the Ray loop, so fail the rollout instead
                raise RuntimeError(f"episode setup refused: {e}") from e
            raise
        _tmsg(f"run end task={task_id} ending={res.ending} reward={res.reward} dt={time.perf_counter() - t0:.1f}s")
        cut = self.response_length
        resp, mask = list(res.response_ids[:cut]), list(res.response_mask[:cut])
        lps = list(res.response_logprobs[:cut]) if want_lp else None
        truncated = len(res.response_ids) > cut
        if res.ending == "stream_error":  # a broken stream must not produce gradient
            mask = [0] * len(mask)
        if not resp:
            pad = getattr(self.tokenizer, "pad_token_id", None)
            resp, mask, lps = [pad if pad is not None else 0], [0], ([0.0] if want_lp else None)
        st = res.stats
        n_guess = st["guess_ok"] + st["guess_missing"]
        info = {"tau2_reward": float(res.reward), "policy_turns": float(st["policy_turns"]), "user_turns": float(st["user_turns"]),
                "agent_tool_calls": float(st["agent_tool_calls"]), "tool_errors": float(st["tool_errors"]),
                "guess_ok_frac": float(st["guess_ok"] / n_guess) if n_guess else 0.0, "transferred": float(st["transferred"]),
                "n_response_tokens": float(len(resp)), "n_mask_tokens": float(sum(mask)), "truncated": float(truncated),
                "gen_s": float(st["gen_s"])}
        info.update({f"ended_{e}": float(res.ending == e) for e in ENDINGS})
        assert tuple(info) == EXTRA_KEYS, "reward_extra_info keys drifted (verl needs identical keys for every sample)"
        score = float(res.reward)
        if self.debug_reward:
            score = debug_reward_value(self.debug_reward, task_id)
        self._dump(task_id, res, time.perf_counter() - t0, debug_score=score if self.debug_reward else None)
        return AgentLoopOutput(prompt_ids=list(res.prompt_ids), response_ids=resp, response_mask=mask, response_logprobs=lps,
                               reward_score=score, num_turns=len(res.messages),
                               metrics=AgentLoopMetrics(generate_sequences=float(st["gen_s"])), extra_fields={"reward_extra_info": info})

    def _dump(self, task_id: str, res: Any, wall_s: float, debug_score: Optional[float] = None) -> None:
        if not self.episode_dir:
            return
        try:
            os.makedirs(self.episode_dir, exist_ok=True)
            row = res.to_dict()
            row["wall_s"] = wall_s
            if debug_score is not None:
                row["debug_reward"] = True
                row["debug_score"] = debug_score
            with open(os.path.join(self.episode_dir, f"episodes_{os.getpid()}.jsonl"), "a") as f:
                f.write(json.dumps(row, default=str) + "\n")
        except Exception:  # a dump problem must never kill a rollout
            pass
