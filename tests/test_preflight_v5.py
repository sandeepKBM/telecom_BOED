"""[telecom_boed] Fix 3: scripts/s5_preflight_v1.sh refusals, launcher defaults (split v5, pm v11), bash syntax. CPU only, no GPU, no Slurm."""
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "scripts" / "s5_preflight_v1.sh"


def _rows(p, n):
    p.write_text("".join('{"a": %d}\n' % i for i in range(n)))
    return str(p)


def _pf(tmp_path, config="s5_grpo_split_b", tag="local_smoke", shim="vllm031_v14", rows=20, batch=4, fused_temp="1", extra=""):
    data = _rows(tmp_path / "d.jsonl", rows)
    env = {k: v for k, v in os.environ.items() if k != "S5_FUSED_TEMP"}
    if fused_temp is not None:
        env["S5_FUSED_TEMP"] = fused_temp
    r = subprocess.run(["bash", "-c", f'source {PRE}; s5_preflight {ROOT} {config} {tag} {shim} {data} {batch} python3 "{extra}"'], env=env, capture_output=True, text=True)
    return r.returncode, r.stderr


def test_ok(tmp_path):
    rc, err = _pf(tmp_path)
    assert rc == 0 and "[preflight] ok" in err and "fused=1" in err


def test_refuse_fused_without_temp(tmp_path):
    rc, err = _pf(tmp_path, fused_temp=None)
    assert rc == 2 and "S5_FUSED_TEMP" in err
    assert _pf(tmp_path, fused_temp="0")[0] == 2
    assert _pf(tmp_path, fused_temp=None, extra="actor_rollout_ref.model.use_fused_kernels=false")[0] == 0  # not fused: no need


def test_refuse_shim_without_dtensor_gather(tmp_path):
    rc, err = _pf(tmp_path, shim="vllm031_v8")
    assert rc == 2 and "DTensor" in err
    assert _pf(tmp_path, shim="vllm031_v13")[0] == 0 and _pf(tmp_path, shim="vllm031_v14")[0] == 0


def test_refuse_rows_below_batch(tmp_path):
    rc, err = _pf(tmp_path, rows=2, batch=4)
    assert rc == 2 and "2 rows < BATCH 4" in err
    assert _pf(tmp_path, rows=4, batch=4)[0] == 0


def test_refuse_split_a_training_tag(tmp_path):
    rc, err = _pf(tmp_path, config="s5_grpo_split_a", tag="s5_train_run")
    assert rc == 2 and "baseline" in err
    assert _pf(tmp_path, config="s5_grpo_split_a", tag="local_smoke_split_a")[0] == 0
    assert _pf(tmp_path, config="s5_grpo_split_a", tag="sync_baseline_1")[0] == 0
    assert _pf(tmp_path, config="s5_grpo_split_b", tag="s5_train_run")[0] == 0


def test_v14_default_data_has_enough_rows():
    data = ROOT / "results/grpo_tasks/smoke/s5_smoke.jsonl"
    if not data.is_file():
        pytest.skip("results/ is not in the repository")
    n = sum(1 for ln in data.read_text().splitlines() if ln.strip())
    assert n >= 4  # default BATCH


def _launch(tmp_path, **env):
    root = tmp_path / "root"
    (root).mkdir(exist_ok=True)
    (root / ".ok").write_text("")
    base = {**os.environ, "ROOT": str(root), "HF_HOME": str(tmp_path), "MODEL_DIR": str(tmp_path), "ADAPTER": str(tmp_path)}
    base.pop("S5_FUSED_TEMP", None)
    base.update(env)
    return subprocess.run(["bash", str(ROOT / "slurm/grpo_local_split_v5.sh")], env=base, capture_output=True, text=True)


def test_split_v5_launcher_refuses(tmp_path):
    r = _launch(tmp_path, CONFIG="s5_grpo_split_a", TAG="s5_real")
    assert r.returncode == 2 and "REFUSE" in r.stderr and "baseline" in r.stderr
    small = _rows(tmp_path / "two.jsonl", 2)
    r = _launch(tmp_path, DATA=small, TAG="local_smoke")
    assert r.returncode == 2 and "rows < BATCH" in r.stderr
    r = _launch(tmp_path, S5_FUSED_TEMP="0", TAG="local_smoke")
    assert r.returncode == 2 and "S5_FUSED_TEMP" in r.stderr
    r = _launch(tmp_path, SHIM="vllm031_v8", TAG="local_smoke")
    assert r.returncode == 2 and "DTensor" in r.stderr


def test_launcher_defaults_in_text():
    s = (ROOT / "slurm/grpo_local_split_v5.sh").read_text()
    for needle in ['SHIM="${SHIM:-vllm031_v14}"', "s5_smoke.jsonl", 'S5_FUSED_TEMP="${S5_FUSED_TEMP:-1}"', "reward.num_workers=1", "+ray_kwargs.ray_init.include_dashboard=false",
                   'SPLIT_EXPANDABLE="${SPLIT_EXPANDABLE:-0}"', "unset PYTORCH_CUDA_ALLOC_CONF", "split_main_v4", "s5_split_check_v2.py", "grpo_excl", "tau2_telecom_v2"]:
        assert needle in s, needle
    p = (ROOT / "slurm/grpo_pm_v11.sbatch").read_text()
    for needle in ['SHIM="${SHIM:-vllm031_v14}"', 'S5_FUSED_TEMP="${S5_FUSED_TEMP:-1}"', "s5_preflight", 'PYTHONPATH="${CFS}/envs/cupy_overlay:${NODE_CACHE}/shim:']:
        assert needle in p, needle


@pytest.mark.parametrize("f", ["slurm/grpo_local_split_v5.sh", "slurm/grpo_local_split_ab_v5.sh", "scripts/split_ab_node_v5.sh", "slurm/grpo_pm_v11.sbatch", "scripts/s5_preflight_v1.sh"])
def test_bash_syntax(f):
    assert subprocess.run(["bash", "-n", str(ROOT / f)]).returncode == 0
