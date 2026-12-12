"""[telecom_boed] grpo_adv_v2: GRPO outcome advantage that EXCLUDES errored episodes from their group's mean and std (registered as "grpo_excl").
Contract with the agent loop (tau2_agent_loop_v2): an errored episode (grader error or stream error) is returned with response_mask all zeros.
verl's non-GRPO branch of compute_advantage passes (token_level_rewards, response_mask, index=uid, config), so "excluded" = response_mask.sum(1) == 0.
* No excluded sample in the batch: computed by verl's own compute_grpo_outcome_advantage (identical result, tested).
* Else per uid: mean/std (torch.std, unbiased, as stock) over NON-excluded samples only; excluded samples get advantage 0 (and mask 0 = no loss).
  A group left with < 2 valid samples gets advantage 0 for all (stock would give a lone sample score/(1+eps) with mean 0 - no baseline exists, so no signal).
  Flat valid groups are NOT special-cased: stock behaviour (score - mean = 0).
Logs `[s5adv] samples= excluded= groups= groups_lt2_valid=` per call. Register with `register()` in the process that computes advantages."""
from __future__ import annotations

import sys
from collections import defaultdict

import torch

NAME = "grpo_excl"


def _stock():
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
    return compute_grpo_outcome_advantage


def grpo_excl_core(token_level_rewards, response_mask, index, epsilon: float = 1e-6, norm_adv_by_std_in_grpo: bool = True, stock=None):
    """Pure version. `stock` = the stock function (verl's), used when nothing is excluded; None = an in-file copy of its arithmetic."""
    excluded = response_mask.sum(dim=-1) == 0
    stats = {"samples": int(response_mask.shape[0]), "excluded": int(excluded.sum()), "groups": len(set(index.tolist() if hasattr(index, "tolist") else index)), "groups_lt2_valid": 0}
    if not bool(excluded.any()):
        if stock is not None:
            return (*stock(token_level_rewards=token_level_rewards, response_mask=response_mask, index=index,
                           epsilon=epsilon, norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo), stats)
        excluded = torch.zeros_like(excluded)
    scores = token_level_rewards.sum(dim=-1)
    out = torch.zeros_like(scores)
    groups = defaultdict(list)
    for i in range(scores.shape[0]):
        groups[index[i]].append(i)
    with torch.no_grad():
        for idxs in groups.values():
            valid = [i for i in idxs if not bool(excluded[i])]
            if len(valid) < 2 and len(valid) != len(idxs):
                stats["groups_lt2_valid"] += 1
                continue  # advantage stays 0
            if len(valid) == 1:  # a genuine single-sample group (no exclusion): stock rule
                out[valid[0]] = scores[valid[0]] / (1.0 + epsilon) if norm_adv_by_std_in_grpo else scores[valid[0]]
                continue
            t = torch.stack([scores[i] for i in valid])
            mean, std = torch.mean(t), torch.std(t)
            for i in valid:
                out[i] = (scores[i] - mean) / (std + epsilon) if norm_adv_by_std_in_grpo else scores[i] - mean
    adv = out.unsqueeze(-1) * response_mask
    return adv, adv, stats


def compute_grpo_excl_advantage(token_level_rewards, response_mask, index, epsilon: float = 1e-6, norm_adv_by_std_in_grpo: bool = True, config=None, **_ignored):
    try:
        stock = _stock()
    except Exception:  # no verl (CPU tests)
        stock = None
    adv, ret, st = grpo_excl_core(token_level_rewards, response_mask, index, epsilon, norm_adv_by_std_in_grpo, stock=stock)
    print(f"[s5adv] samples={st['samples']} excluded={st['excluded']} groups={st['groups']} groups_lt2_valid={st['groups_lt2_valid']}", file=sys.stderr, flush=True)
    return adv, ret


def register() -> bool:
    """Register under 'grpo_excl' in verl's ADV_ESTIMATOR_REGISTRY (idempotent). Returns True when newly registered."""
    from verl.trainer.ppo import core_algos
    if NAME in core_algos.ADV_ESTIMATOR_REGISTRY:
        return False
    core_algos.register_adv_est(NAME)(compute_grpo_excl_advantage)
    return True
