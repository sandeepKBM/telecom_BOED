"""[telecom_boed] grpo_adv_v3: estimator "grpo_excl_flat" = grpo_excl (v2, unchanged) + FLAT GROUPS DROPPED FROM THE LOSS (user ruling 2026-12-01).

Rule. Per uid group, over the NON-errored samples (response_mask.sum > 0; errored episodes arrive with an all-zero mask from tau2_agent_loop_v2):
  * >= 2 valid samples and all rewards equal  -> "flat": dropped.
  * < 2 valid samples                          -> "lt2": dropped (counted separately).
  * otherwise                                  -> kept (stats as grpo_excl, which is verl's stock arithmetic when nothing is errored).
Dropped = advantage 0 AND response_mask 0 for every sample of the group, so the samples leave the token-mean denominator
(verl: loss = -masked_sum(logp*adv, loss_mask) / batch_num_tokens, batch_num_tokens = all-reduced loss_mask.sum()).
WHERE THE MASK IS ZEROED. An advantage estimator returns only advantages. The actor loss reads batch.batch["response_mask"] (RayPPOTrainer._update_actor ->
to_tensordict -> left_right_2_no_padding sets loss_mask = response_mask). So the mask is zeroed on the DataProto right after compute_advantage returns and before the
actor update: `wrap_compute_advantage` wraps the module-level compute_advantage that the trainer's fit calls (verl.trainer.ppo.ray_trainer for the colocated entry,
verl.experimental.separation.ray_trainer for the split entry; both look the name up in their module globals at call time). The estimator itself also zeroes the flat/lt2
advantages (a flat group's score-mean can be ~1e-8, which stock divides by eps=1e-6 into a nonzero advantage).
Edge case: every group dropped -> no valid loss token; the trainer hook skips the actor update for the step (no 0/0) and logs s5/update_skipped=1.
Metrics per step (published through LAST, consumed by the trainer hooks): s5/flat_groups, s5/flat_share_groups, s5/flat_share_tokens, s5/lt2_groups, s5/kept_groups,
s5/kept_samples, s5/errored_samples, s5/errored_mask_fixed, s5/update_skipped. Shares: groups / all groups, tokens / all valid tokens before the drop.
Errored flags (eval_error / stream_error in non_tensor_batch) with a nonzero mask would be a loop-contract violation: the wrapper zeroes that mask BEFORE the advantage
call and counts it in s5/errored_mask_fixed (should be 0).
Nothing flat / errored / lt2 -> the wrapper changes nothing and the estimator output is identical to grpo_excl (= stock, tested)."""
from __future__ import annotations

import sys
from collections import defaultdict

import torch

from telecom_boed.learn.grpo_adv_v2 import grpo_excl_core

NAME = "grpo_excl_flat"
LAST: dict = {}  # stats of the most recent wrapped compute_advantage call; the trainer hooks pop it


def _uids(index):
    return index.tolist() if hasattr(index, "tolist") else list(index)


def plan_drop(token_level_rewards, response_mask, index):
    """Pure. Returns (drop bool[B], stats dict). Decided over non-errored samples (mask.sum > 0) only."""
    scores = token_level_rewards.sum(dim=-1)
    ntok = response_mask.sum(dim=-1)
    valid = ntok > 0
    uids = _uids(index)
    groups = defaultdict(list)
    for i, u in enumerate(uids):
        groups[u].append(i)
    drop = torch.zeros(scores.shape[0], dtype=torch.bool, device=scores.device)
    flat = lt2 = kept = 0
    flat_tok = 0.0
    for idxs in groups.values():
        v = [i for i in idxs if bool(valid[i])]
        if len(v) < 2:
            lt2 += 1
            drop[idxs] = True
        elif len({float(scores[i]) for i in v}) == 1:
            flat += 1
            flat_tok += float(sum(float(ntok[i]) for i in v))
            drop[idxs] = True
        else:
            kept += 1
    ng = len(groups)
    tot_tok = float(ntok.sum())
    stats = {
        "s5/flat_groups": float(flat), "s5/flat_share_groups": flat / ng if ng else 0.0,
        "s5/flat_share_tokens": flat_tok / tot_tok if tot_tok > 0 else 0.0,
        "s5/lt2_groups": float(lt2), "s5/kept_groups": float(kept),
        "s5/kept_samples": float(int((~drop & valid).sum())), "s5/errored_samples": float(int((~valid).sum())),
    }
    return drop, stats


def grpo_excl_flat_core(token_level_rewards, response_mask, index, epsilon: float = 1e-6, norm_adv_by_std_in_grpo: bool = True, stock=None):
    adv, ret, st = grpo_excl_core(token_level_rewards, response_mask, index, epsilon, norm_adv_by_std_in_grpo, stock=stock)
    drop, pst = plan_drop(token_level_rewards, response_mask, index)
    if bool(drop.any()):
        adv = adv.clone(); ret = ret.clone()
        adv[drop] = 0.0; ret[drop] = 0.0
    st = {**st, **pst}
    return adv, ret, st


def compute_grpo_excl_flat_advantage(token_level_rewards, response_mask, index, epsilon: float = 1e-6, norm_adv_by_std_in_grpo: bool = True, config=None, **_ignored):
    try:
        from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage as stock
    except Exception:  # no verl (CPU tests)
        stock = None
    adv, ret, st = grpo_excl_flat_core(token_level_rewards, response_mask, index, epsilon, norm_adv_by_std_in_grpo, stock=stock)
    print(f"[s5adv] samples={st['samples']} excluded={st['excluded']} groups={st['groups']} groups_lt2_valid={st['groups_lt2_valid']} "
          f"flat={int(st['s5/flat_groups'])} lt2={int(st['s5/lt2_groups'])} kept={int(st['s5/kept_groups'])}", file=sys.stderr, flush=True)
    return adv, ret


def register() -> bool:
    """Register under 'grpo_excl_flat' in verl's ADV_ESTIMATOR_REGISTRY (idempotent). Returns True when newly registered."""
    from verl.trainer.ppo import core_algos
    if NAME in core_algos.ADV_ESTIMATOR_REGISTRY:
        return False
    core_algos.register_adv_est(NAME)(compute_grpo_excl_flat_advantage)
    return True


def wrap_compute_advantage(orig, response_mask_fn=None):
    """Wrap verl's compute_advantage. Pass-through unless adv_estimator == grpo_excl_flat. Fills LAST. `response_mask_fn(data)` builds the mask if absent (verl's compute_response_mask)."""
    if getattr(orig, "_s5_flat_wrapped", False):
        return orig

    def wrapped(data, adv_estimator=None, *args, **kwargs):
        if str(getattr(adv_estimator, "value", adv_estimator)) != NAME:
            return orig(data, adv_estimator, *args, **kwargs)
        if "response_mask" not in data.batch.keys():
            data.batch["response_mask"] = response_mask_fn(data)
        mask = data.batch["response_mask"]
        fixed = 0
        for k in ("eval_error", "stream_error"):
            if k in data.non_tensor_batch:
                flag = torch.as_tensor([float(x) > 0 for x in data.non_tensor_batch[k]], device=mask.device)
                bad = flag & (mask.sum(dim=-1) > 0)
                fixed += int(bad.sum())
                if bool(bad.any()):
                    mask[bad] = 0
        drop, st = plan_drop(data.batch["token_level_rewards"], mask, data.non_tensor_batch["uid"])
        data = orig(data, adv_estimator, *args, **kwargs)
        if bool(drop.any()):
            data.batch["response_mask"][drop] = 0
            for k in ("advantages", "returns"):
                if k in data.batch.keys():
                    data.batch[k][drop] = 0
        st["s5/errored_mask_fixed"] = float(fixed)
        st["s5/update_skipped"] = float(int((data.batch["response_mask"].sum(dim=-1) > 0).sum()) == 0)
        LAST.clear(); LAST.update(st)
        print("[s5flat] " + " ".join(f"{k[3:]}={v:g}" for k, v in st.items()), file=sys.stderr, flush=True)
        return data

    wrapped._s5_flat_wrapped = True
    return wrapped


def install(module) -> bool:
    """Replace module.compute_advantage by the wrapped version (idempotent). Must run in the process that runs fit()."""
    f = module.compute_advantage
    if getattr(f, "_s5_flat_wrapped", False):
        return False
    module.compute_advantage = wrap_compute_advantage(f, getattr(module, "compute_response_mask", None))
    return True


def pop_stats() -> dict:
    st = dict(LAST)
    LAST.clear()
    return st


def legacy_trainer_cls(base):
    """Subclass of verl's RayPPOTrainer (colocated entry): actor update skipped when the whole batch is dropped; s5/* metrics ride the actor metrics."""
    class FlatDropTrainer(base):
        def _update_actor(self, batch):
            st = pop_stats()
            if st.get("s5/update_skipped"):
                from verl import DataProto
                print("[s5flat] every group dropped: actor update SKIPPED this step", file=sys.stderr, flush=True)
                return DataProto(meta_info={"metrics": st})
            out = super()._update_actor(batch)
            out.meta_info["metrics"].update(st)
            return out
    return FlatDropTrainer


def split_trainer_cls(base):
    """Subclass of the one-step-off trainer (split entry): same behaviour through self.metrics."""
    class FlatDropSplitTrainer(base):
        def _fit_compute_advantage(self, batch):
            batch = super()._fit_compute_advantage(batch)
            self._s5_flat = pop_stats()
            self.metrics.update(self._s5_flat)
            return batch

        def _fit_update_actor(self, batch):
            if getattr(self, "_s5_flat", {}).get("s5/update_skipped"):
                print("[s5flat] every group dropped: actor update SKIPPED this step", file=sys.stderr, flush=True)
                return batch
            return super()._fit_update_actor(batch)
    return FlatDropSplitTrainer
