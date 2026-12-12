"""[telecom_boed] Fix 2: errored episodes excluded from group mean/std and the loss. Stock GRPO is the arithmetic of verl's own
compute_grpo_outcome_advantage, exec'd from the read-only verl source (verl itself is not importable on CPU here: needs ray)."""
import ast
import types
from collections import defaultdict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from telecom_boed.learn import grpo_adv_v2 as G  # noqa: E402

VERL_SRC = Path("/common/users/ss5772/external/verl/verl/trainer/ppo/core_algos.py")


def _stock():
    if not VERL_SRC.exists():
        pytest.skip("verl source not reachable")
    tree = ast.parse(VERL_SRC.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compute_grpo_outcome_advantage")
    fn.decorator_list = []
    ns = {"torch": torch, "defaultdict": defaultdict, "Optional": __import__("typing").Optional, "Any": object, "np": __import__("numpy") if _has_np() else None}
    ns["AlgoConfig"] = object
    exec(compile(ast.Module([fn], []), str(VERL_SRC), "exec"), ns)  # noqa: S102
    return ns["compute_grpo_outcome_advantage"]


def _has_np():
    try:
        import numpy  # noqa: F401
        return True
    except ImportError:
        return False


def _batch(rewards, uids, L=5, lens=None):
    B = len(rewards)
    lens = lens or [L] * B
    mask = torch.zeros(B, L)
    for i, n in enumerate(lens):
        mask[i, :n] = 1
    tl = torch.zeros(B, L)
    for i, n in enumerate(lens):  # outcome reward sits on the last valid token
        if n:
            tl[i, n - 1] = rewards[i]
    import numpy as np
    return tl, mask, np.array(uids, dtype=object)


def test_reproduces_stock_when_nothing_errored():
    stock = _stock()
    g = torch.Generator().manual_seed(0)
    rewards = [float(x) for x in torch.randint(0, 2, (24,), generator=g)]
    uids = [f"u{i // 4}" for i in range(24)]
    tl, mask, idx = _batch(rewards, uids, lens=[int(x) for x in torch.randint(1, 6, (24,), generator=g)])
    for norm in (True, False):
        a0, r0 = stock(token_level_rewards=tl.clone(), response_mask=mask, index=idx, norm_adv_by_std_in_grpo=norm)
        a1, r1 = G.compute_grpo_excl_advantage(tl.clone(), mask, idx, norm_adv_by_std_in_grpo=norm)          # route: stock function absent (no verl)
        a2, r2, st = G.grpo_excl_core(tl.clone(), mask, idx, norm_adv_by_std_in_grpo=norm, stock=lambda **k: stock(**k))  # route: delegates to stock
        assert torch.equal(a0, a1) and torch.equal(a0, r1) and torch.equal(a0, a2) and st["excluded"] == 0


def test_singleton_groups_match_stock():
    stock = _stock()
    tl, mask, idx = _batch([1.0, 0.0, 1.0, 0.0, 1.0], ["a", "b", "b", "c", "c"])
    assert torch.equal(stock(token_level_rewards=tl.clone(), response_mask=mask, index=idx)[0], G.compute_grpo_excl_advantage(tl.clone(), mask, idx)[0])


def test_errored_excluded_from_mean_and_std():
    stock = _stock()
    # group u0: rewards 1,0,1,0 where sample 3 errored (reward 0, mask 0). valid = [1,0,1]
    tl, mask, idx = _batch([1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0], ["u0"] * 4 + ["u1"] * 4, lens=[5, 5, 5, 0, 5, 5, 5, 5])
    adv, _ = G.compute_grpo_excl_advantage(tl, mask, idx)
    ref = stock(token_level_rewards=tl[[0, 1, 2]].clone(), response_mask=mask[[0, 1, 2]], index=idx[[0, 1, 2]])[0]
    assert torch.allclose(adv[:3], ref)                       # group u0 stats from its 3 valid samples only
    assert float(adv[3].abs().sum()) == 0.0                   # the errored sample: advantage 0 and mask 0
    ref1 = stock(token_level_rewards=tl[4:].clone(), response_mask=mask[4:], index=idx[4:])[0]
    assert torch.allclose(adv[4:], ref1)                      # other group untouched
    # if the errored 0.0 had been counted, the mean/std would differ
    naive = stock(token_level_rewards=tl.clone(), response_mask=torch.ones_like(mask), index=idx)[0]
    assert not torch.allclose(naive[:3, 0], adv[:3, 0])


def test_group_with_fewer_than_two_valid_gets_zero():
    tl, mask, idx = _batch([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], ["a", "a", "a", "b", "b", "b"], lens=[5, 0, 0, 5, 5, 5])
    adv, _ = G.compute_grpo_excl_advantage(tl, mask, idx)
    assert float(adv[:3].abs().sum()) == 0.0 and float(adv[3:].abs().sum()) >= 0.0


def test_flat_valid_group_stays_flat_stock_behaviour():
    tl, mask, idx = _batch([1.0, 1.0, 1.0, 0.0], ["a"] * 4, lens=[5, 5, 5, 0])
    adv, _ = G.compute_grpo_excl_advantage(tl, mask, idx)
    assert float(adv.abs().sum()) == 0.0


def test_register_uses_registry(monkeypatch):
    reg = {}
    core = types.SimpleNamespace(ADV_ESTIMATOR_REGISTRY=reg, register_adv_est=lambda n: (lambda f: reg.__setitem__(n, f) or f))
    import sys
    monkeypatch.setitem(sys.modules, "verl", types.ModuleType("verl"))
    monkeypatch.setitem(sys.modules, "verl.trainer", types.ModuleType("verl.trainer"))
    pkg = types.ModuleType("verl.trainer.ppo")
    pkg.core_algos = core
    monkeypatch.setitem(sys.modules, "verl.trainer.ppo", pkg)
    assert G.register() is True and G.register() is False and reg["grpo_excl"] is G.compute_grpo_excl_advantage


def test_agent_loop_v2_masks_and_flags():
    from telecom_boed.learn import tau2_agent_loop_v2 as A
    from telecom_boed.learn.tau2_episode_v2 import excluded_reason
    R = lambda ex: types.SimpleNamespace(stats={"excluded": ex})  # noqa: E731
    assert excluded_reason("stream_error", {"eval_error": "x"}) == "stream_error" and excluded_reason("user_stop", {"eval_error": "x"}) == "eval_error"
    assert excluded_reason("user_stop", {}) == ""
    _, m, _, f = A.finalize_fields(R(""), [1, 2, 3], [1, 1, 0], None, False, 0)
    assert m == [1, 1, 0] and f == {"eval_error": 0.0, "stream_error": 0.0}      # unchanged when not errored
    _, m, _, f = A.finalize_fields(R("eval_error"), [1, 2, 3], [1, 1, 1], None, False, 0)
    assert m == [0, 0, 0] and f == {"eval_error": 1.0, "stream_error": 0.0}
    _, m, _, f = A.finalize_fields(R("stream_error"), [1, 2], [1, 1], None, False, 0)
    assert m == [0, 0] and f == {"eval_error": 0.0, "stream_error": 1.0}
    assert A.EXTRA_KEYS_V2[-2:] == ("eval_error", "stream_error")
