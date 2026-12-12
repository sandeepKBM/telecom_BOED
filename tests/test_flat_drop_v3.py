"""[telecom_boed] Flat-group drop (grpo_excl_flat, grpo_adv_v3 + trainer hooks) and the v12/v6 launchers. CPU only; verl is stubbed (ray is not installed here)."""
import ast
import os
import subprocess
import sys
import types
from collections import defaultdict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from telecom_boed.learn import grpo_adv_v3 as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VERL_SRC = Path("/common/users/ss5772/external/verl/verl/trainer/ppo/core_algos.py")


def _stock():
    if not VERL_SRC.exists():
        pytest.skip("verl source not reachable")
    fn = next(n for n in ast.parse(VERL_SRC.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "compute_grpo_outcome_advantage")
    fn.decorator_list = []
    ns = {"torch": torch, "defaultdict": defaultdict, "Optional": __import__("typing").Optional, "Any": object, "AlgoConfig": object, "np": __import__("numpy")}
    exec(compile(ast.Module([fn], []), str(VERL_SRC), "exec"), ns)  # noqa: S102
    return ns["compute_grpo_outcome_advantage"]


class Data:
    def __init__(self, rewards, uids, lens=None, L=5, flags=None):
        B = len(rewards)
        lens = lens or [L] * B
        mask = torch.zeros(B, L)
        for i, n in enumerate(lens):
            mask[i, :n] = 1
        tl = torch.zeros(B, L)
        for i, n in enumerate(lens):
            if n:
                tl[i, n - 1] = rewards[i]
        self.batch = {"response_mask": mask, "token_level_rewards": tl}
        self.non_tensor_batch = {"uid": list(uids)}
        if flags is not None:
            self.non_tensor_batch["eval_error"] = list(flags)
        self.meta_info = {}


def _orig(stock=None):
    def orig(data, adv_estimator, **kw):
        a, r = F.compute_grpo_excl_flat_advantage(data.batch["token_level_rewards"], data.batch["response_mask"], data.non_tensor_batch["uid"], config=None)
        data.batch["advantages"], data.batch["returns"] = a, r
        return data
    return orig


def _run(d):
    F.LAST.clear()
    w = F.wrap_compute_advantage(_orig(), lambda x: None)
    return w(d, adv_estimator="grpo_excl_flat", gamma=1.0), dict(F.LAST)


def test_mixed_batch_masks():
    # a: mixed 1,0,1,0 | b: flat 1,1,1,1 | c: 3 valid flat 0 + 1 errored(mask 0, reward 0) | d: 1 valid + 3 errored | e: mixed with one errored
    r = [1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0]
    u = ["a"] * 4 + ["b"] * 4 + ["c"] * 4 + ["d"] * 4 + ["e"] * 4
    lens = [5] * 4 + [5] * 4 + [5, 5, 5, 0] + [5, 0, 0, 0] + [5, 5, 5, 0]
    d, st = _run(Data(r, u, lens))
    m = d.batch["response_mask"].sum(1)
    assert m[:4].tolist() == [5] * 4                       # a kept
    assert m[4:8].sum() == 0 and m[8:12].sum() == 0 and m[12:16].sum() == 0   # b flat, c flat (over valid only), d lt2: all samples out
    assert m[16:19].tolist() == [5, 5, 5] and m[19] == 0   # e kept, its errored sample stays out
    assert float(d.batch["advantages"][4:16].abs().sum()) == 0.0
    assert float(d.batch["advantages"][:4].abs().sum()) > 0 and float(d.batch["advantages"][16:19].abs().sum()) > 0
    assert st["s5/flat_groups"] == 2 and st["s5/lt2_groups"] == 1 and st["s5/kept_groups"] == 2
    assert st["s5/kept_samples"] == 7 and st["s5/errored_samples"] == 5 and st["s5/update_skipped"] == 0.0
    assert st["s5/flat_share_groups"] == pytest.approx(0.4) and st["s5/flat_share_tokens"] == pytest.approx(35 / 75)


def test_all_flat_batch_skips_update_without_crash():
    d, st = _run(Data([1, 1, 0, 0, 0, 0], ["a", "a", "b", "b", "c", "c"]))
    assert float(d.batch["response_mask"].sum()) == 0 and st["s5/update_skipped"] == 1.0 and st["s5/kept_groups"] == 0
    assert float(d.batch["advantages"].abs().sum()) == 0.0
    # split trainer hook: actor update not called, metrics land in self.metrics
    F.LAST.clear(); F.LAST.update(st)

    class Base:
        def __init__(self):
            self.metrics = {}; self.updated = 0
        def _fit_compute_advantage(self, batch):
            return batch
        def _fit_update_actor(self, batch):
            self.updated += 1; return batch
    t = F.split_trainer_cls(Base)()
    t._fit_compute_advantage("b"); t._fit_update_actor("b")
    assert t.updated == 0 and t.metrics["s5/update_skipped"] == 1.0


def test_legacy_hook_skip_and_metrics(monkeypatch):
    class DP:
        def __init__(self, meta_info=None):
            self.meta_info = meta_info or {}
    vm = types.ModuleType("verl"); vm.DataProto = DP
    monkeypatch.setitem(sys.modules, "verl", vm)

    class Base:
        calls = 0
        def _update_actor(self, batch):
            Base.calls += 1; return DP({"metrics": {"actor/loss": [1.0]}})
    T = F.legacy_trainer_cls(Base)()
    F.LAST.clear(); F.LAST.update({"s5/update_skipped": 1.0, "s5/flat_groups": 3.0})
    out = T._update_actor(None)
    assert Base.calls == 0 and out.meta_info["metrics"]["s5/flat_groups"] == 3.0
    F.LAST.clear(); F.LAST.update({"s5/update_skipped": 0.0, "s5/flat_groups": 1.0})
    out = T._update_actor(None)
    assert Base.calls == 1 and out.meta_info["metrics"]["s5/flat_groups"] == 1.0 and out.meta_info["metrics"]["actor/loss"] == [1.0]


def test_errored_flag_with_nonzero_mask_is_fixed_and_excluded():
    # sample 3 flagged errored but mask nonzero (contract violation): mask zeroed BEFORE advantage, group stats over the 3 valid
    d, st = _run(Data([1, 0, 1, 0, 1, 0], ["a"] * 4 + ["b"] * 2, flags=[0, 0, 0, 1, 0, 0]))
    assert st["s5/errored_mask_fixed"] == 1.0 and float(d.batch["response_mask"][3].sum()) == 0
    ref = _stock()(token_level_rewards=torch.tensor([[1.0], [0.0], [1.0]]), response_mask=torch.ones(3, 1), index=["a"] * 3)[0]
    assert torch.allclose(d.batch["advantages"][:3, 0], ref[:, 0])


def test_bit_exact_stock_when_nothing_flat_or_errored():
    stock = _stock()
    r = [1, 0, 1, 0, 1, 1, 0, 0]
    u = ["a"] * 4 + ["b"] * 4
    d0 = Data(r, u, lens=[3, 5, 4, 5, 5, 2, 5, 5])
    mask0 = d0.batch["response_mask"].clone()
    d, st = _run(d0)
    s_adv, s_ret = stock(token_level_rewards=d.batch["token_level_rewards"].clone(), response_mask=mask0, index=u)
    assert torch.equal(d.batch["advantages"], s_adv) and torch.equal(d.batch["returns"], s_ret)
    assert torch.equal(d.batch["response_mask"], mask0)
    assert st["s5/flat_groups"] == 0 and st["s5/lt2_groups"] == 0 and st["s5/update_skipped"] == 0.0


def test_passthrough_for_other_estimators():
    seen = {}
    w = F.wrap_compute_advantage(lambda data, adv_estimator, **kw: seen.setdefault("a", adv_estimator) and data, None)
    d = Data([1, 1], ["a", "a"])
    assert w(d, adv_estimator="grpo") is d and seen["a"] == "grpo" and float(d.batch["response_mask"].sum()) == 10


def test_register_and_install(monkeypatch):
    reg = {}
    core = types.SimpleNamespace(ADV_ESTIMATOR_REGISTRY=reg, register_adv_est=lambda n: (lambda f: reg.__setitem__(n, f) or f))
    pkg = types.ModuleType("verl.trainer.ppo"); pkg.core_algos = core
    for n, m in (("verl", types.ModuleType("verl")), ("verl.trainer", types.ModuleType("verl.trainer")), ("verl.trainer.ppo", pkg)):
        monkeypatch.setitem(sys.modules, n, m)
    assert F.register() is True and F.register() is False and reg["grpo_excl_flat"] is F.compute_grpo_excl_flat_advantage
    mod = types.SimpleNamespace(compute_advantage=lambda d, **k: d, compute_response_mask=lambda d: None)
    assert F.install(mod) is True and F.install(mod) is False and mod.compute_advantage._s5_flat_wrapped


# ---- launchers ----
def _v12(**env):
    e = {k: v for k, v in os.environ.items() if k not in ("S5_FUSED_TEMP", "STEPS", "BATCH", "ALLOW_FULL", "DATA", "N")}
    e.update(PKG=str(ROOT), ADAPTER="/x", TAG="t1", MODEL_DIR="/m", DRY_RUN="1")
    e.update(env)
    return subprocess.run(["bash", str(ROOT / "slurm/grpo_pm_v12.sbatch")], env=e, capture_output=True, text=True)


@pytest.mark.parametrize("f", ["slurm/grpo_pm_v12.sbatch", "slurm/grpo_local_split_v6.sh", "slurm/grpo_local_split_ab_v6.sh", "scripts/split_ab_node_v6.sh"])
def test_bash_syntax(f):
    assert subprocess.run(["bash", "-n", str(ROOT / f)], capture_output=True).returncode == 0


def test_v12_dry_run_defaults():
    r = _v12()
    assert r.returncode == 0, r.stderr
    out = r.stdout
    for need in ("telecom_boed.learn.pm_main_v1", "algorithm.adv_estimator=grpo_excl_flat", "default_agent_loop=tau2_telecom_v2", "agent_loops_tau2_v2.yaml",
                 "s5sel_train54.jsonl", "algorithm.rollout_correction.bypass_mode=true", "+telecom_s5.user_temperature=0.7", "rollout.n=8",
                 "trainer.total_training_steps=1 ", "data.train_batch_size=20", "S5_DYN_SAMPLE=1", "S5_DYN_POOL="):
        assert need in out, need
    assert out.count("s5sel_train54.jsonl") == 3 and "PYTHONPATH(first)=/global/cfs/cdirs/m4431/kbmkbm/envs/cupy_overlay" in out


def test_v12_refuses_long_runs_without_allow_full():
    r = _v12(STEPS="3")
    assert r.returncode == 2 and "ALLOW_FULL" in r.stderr
    assert _v12(STEPS="2").returncode == 0
    assert _v12(STEPS="20", ALLOW_FULL="1").returncode == 0
    assert _v12(STEPS="x").returncode == 2


def test_v12_preflight_still_refuses():
    assert _v12(BATCH="100").returncode == 2           # 54 rows < 100
    assert _v12(S5_FUSED_TEMP="0").returncode == 2


def test_v6_defaults_by_grep():
    t = (ROOT / "slurm/grpo_local_split_v6.sh").read_text()
    assert 'ADV="${ADV:-grpo_excl_flat}"' in t and "algorithm.adv_estimator=${ADV}" in t and "telecom_boed.learn.split_main_v5" in t and "split_main_v4" not in t
    assert "grpo_local_split_v6.sh" in (ROOT / "slurm/grpo_local_split_ab_v6.sh").read_text()
    assert "grpo_local_split_ab_v6.sh" in (ROOT / "scripts/split_ab_node_v6.sh").read_text().replace("# v6", "")
    assert "s5_preflight_v1.sh" in t


def test_entries_parse_and_reference_hooks():
    for f, needs in (("pm_main_v1.py", ["install(RT)", "legacy_trainer_cls", "main_ppo_v0"]), ("split_main_v5.py", ["split_trainer_cls", "install(_sep)", "register()"])):
        src = (ROOT / "src/telecom_boed/learn" / f).read_text()
        ast.parse(src)
        for n in needs:
            assert n in src, (f, n)
