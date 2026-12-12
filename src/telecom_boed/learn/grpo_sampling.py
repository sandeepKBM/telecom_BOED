"""[telecom_boed] S5 GRPO dynamic sampling (DAPO-style group filter + region task sampler). Pure python; the verl hook lives in
shims/vllm031_v8 (wraps RayPPOTrainer.async_rollout_manager.generate_sequences when S5_DYN_SAMPLE=1).

* A group = the N samples of one prompt (same `uid`). A group whose rewards are all equal (all 0 or all 1) has zero GRPO advantage.
  `flat_groups` finds them; the hook regenerates each one with a new task (same uid, same N), up to `max_rounds` extra rounds, so
  the batch size stays fixed.
* Replacement tasks come from `RegionSampler`: region = (intent, fault-count bucket <=3 / 4-5 / >=6) from eval.metrics.parse_task_id;
  per-task pass rate = EMA of its groups' mean reward (unseen = 0.5). Picks prefer tasks with pass rate inside `band` (default
  0.1-0.9), visiting regions round-robin so every region keeps coverage, random within a region (seeded).
* The pool is a GRPO task jsonl built by scripts/s5_build_tasks.py (train-safe ids only); this module adds no task of its own.
"""
from __future__ import annotations

import json
import random
from typing import Iterable, Optional, Sequence

from telecom_boed.eval.metrics import parse_task_id


def region_of(task_id: str) -> tuple[str, str]:
    intent, faults, _persona = parse_task_id(task_id)
    n = len(faults)
    return intent, ("<=3" if n <= 3 else "4-5" if n <= 5 else ">=6")


def flat_groups(uids: Sequence, scores: Sequence[float]) -> list[tuple[object, list[int]]]:
    """[(uid, row indices)] for groups whose scores are all equal, in first-seen order."""
    rows: dict = {}
    for i, u in enumerate(uids):
        rows.setdefault(u, []).append(i)
    return [(u, idx) for u, idx in rows.items() if len({float(scores[i]) for i in idx}) == 1]


class RegionSampler:
    def __init__(self, pool_rows: Iterable[dict], band: tuple[float, float] = (0.1, 0.9), ema: float = 0.5, seed: int = 0):
        self.rows = {r["extra_info"]["task_id"]: r for r in pool_rows}
        if not self.rows:
            raise ValueError("RegionSampler: empty task pool")
        self.band, self.ema = band, ema
        self.p: dict[str, float] = {}
        self.rng = random.Random(seed)
        self._next_region = 0

    @classmethod
    def from_jsonl(cls, path: str, **kw) -> "RegionSampler":
        with open(path) as fh:
            return cls([json.loads(ln) for ln in fh if ln.strip()], **kw)

    def pass_rate(self, task_id: str) -> float:
        return self.p.get(task_id, 0.5)

    def update(self, task_id: str, mean_reward: float) -> None:
        old = self.p.get(task_id)
        self.p[task_id] = float(mean_reward) if old is None else (1 - self.ema) * old + self.ema * float(mean_reward)

    def pick(self, k: int, exclude: Optional[set] = None) -> list[dict]:
        """k pool rows, not in `exclude`, in-band first, regions round-robin; fewer than k if the pool runs out."""
        exclude = set(exclude or ())
        lo, hi = self.band
        out: list[dict] = []
        for in_band in (True, False):  # pass 1: in-band tasks, regions round-robin; pass 2: the rest
            by_region: dict = {}
            for tid in sorted(self.rows):
                if tid not in exclude and (lo < self.pass_rate(tid) < hi) == in_band:
                    by_region.setdefault(region_of(tid), []).append(tid)
            for v in by_region.values():
                self.rng.shuffle(v)
            regions = sorted(by_region)
            while len(out) < k and any(by_region.values()):
                reg = regions[self._next_region % len(regions)]
                self._next_region += 1
                if by_region[reg]:
                    tid = by_region[reg].pop(0)
                    exclude.add(tid)
                    out.append(self.rows[tid])
        return out


TRAINER_KEYS = ("data_source", "reward_model", "extra_info", "uid")  # also in the trainer's batch: batch.union() asserts equality


def dyn_generate(gen, prompts, sampler: RegionSampler, max_rounds: int = 2, n_div: int = 1, log=print):
    """gen(prompts) -> output DataProto (verl AgentLoopManager.generate_sequences). Regenerates flat groups with new pool tasks,
    splices the new rows into the output in place (agent-loop outputs are padded to fixed prompt/response lengths, so shapes match),
    restores TRAINER_KEYS of replaced rows to the original values, and adds non-tensor `s5_task_id` (the task actually played).
    n_div: rows per regeneration call must divide by it (verl chunks the batch over its agent-loop workers)."""
    import numpy as np
    import torch

    out = gen(prompts)
    if prompts.meta_info.get("validate", False):
        return out
    uids = list(prompts.non_tensor_batch["uid"])
    scores = [float(x) for x in out.batch["rm_scores"].sum(-1).tolist()]
    played = [ei["task_id"] for ei in prompts.non_tensor_batch["extra_info"]]

    def _update(groups):
        for _u, ii in groups:
            sampler.update(played[ii[0]], sum(scores[i] for i in ii) / len(ii))

    all_groups = {}
    for i, u in enumerate(uids):
        all_groups.setdefault(u, []).append(i)
    _update(list(all_groups.items()))
    flat = flat_groups(uids, scores)
    stats = {"groups": len(all_groups), "flat_first": len(flat), "replaced": 0, "rounds": 0}
    while flat and stats["rounds"] < max_rounds:
        new_rows = sampler.pick(len(flat), exclude=set(played))
        groups = flat[:len(new_rows)]
        while groups and sum(len(ii) for _u, ii in groups) % n_div:
            groups = groups[:-1]
        if not groups:
            break
        stats["rounds"] += 1
        idx = [i for _u, ii in groups for i in ii]
        sub = prompts.select_idxs(idx)
        nt = sub.non_tensor_batch
        for key in ("extra_info", "raw_prompt", "reward_model", "data_source"):
            if key in nt:
                nt[key] = nt[key].copy()
        k = 0
        for (_u, ii), row in zip(groups, new_rows):
            for _ in ii:
                nt["extra_info"][k] = dict(row["extra_info"])
                if "raw_prompt" in nt:
                    nt["raw_prompt"][k] = row["prompt"]
                if "reward_model" in nt:
                    nt["reward_model"][k] = row["reward_model"]
                if "data_source" in nt:
                    nt["data_source"][k] = row["data_source"]
                k += 1
        sub_out = gen(sub)
        for key in out.batch.keys():
            if tuple(out.batch[key].shape[1:]) != tuple(sub_out.batch[key].shape[1:]):
                raise RuntimeError(f"dyn_generate: shape of {key} differs between calls ({tuple(out.batch[key].shape)} vs "
                                   f"{tuple(sub_out.batch[key].shape)}); cannot splice")
        out.batch[torch.tensor(idx)] = sub_out.batch
        for key, arr in out.non_tensor_batch.items():
            if key in TRAINER_KEYS or key not in sub_out.non_tensor_batch:
                continue
            for j, i in enumerate(idx):
                arr[i] = sub_out.non_tensor_batch[key][j]
        sub_scores = [float(x) for x in sub_out.batch["rm_scores"].sum(-1).tolist()]
        for j, i in enumerate(idx):
            scores[i] = sub_scores[j]
            played[i] = nt["extra_info"][j]["task_id"]
        _update(groups)
        stats["replaced"] += len(groups)
        flat = flat_groups(uids, scores)
    stats["flat_final"] = len(flat)
    out.non_tensor_batch["s5_task_id"] = np.array(played, dtype=object)
    out.meta_info.setdefault("timing", {}).update({f"s5dyn_{k}": float(v) for k, v in stats.items()})
    log(f"[s5dyn] {stats} pass_rates={ {t[:40]: round(p, 2) for t, p in list(sampler.p.items())[:8]} }")
    return out
