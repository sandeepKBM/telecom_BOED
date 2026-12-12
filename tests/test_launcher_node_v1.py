"""[telecom_boed] S6 full-node launcher: syntax, per-worker config lists, worker isolation (CPU only, no Slurm)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

SL = Path(__file__).resolve().parents[1] / "slurm"
NODE, WORKER, V3 = SL / "tau2_launch_node_v1.sbatch", SL / "tau2_node_worker_v1.sh", SL / "tau2_launch_l2_v3.sbatch"


def test_bash_syntax():
    for p in (NODE, WORKER):
        subprocess.run(["bash", "-n", str(p)], check=True)


def test_dry_run_lists_shards_per_worker():
    env = {**os.environ, "DRY_RUN": "1", "STEMS": "s6a_teacher_t07x4 s6b_teacher_terse", "NGPU": "4"}
    out = subprocess.run(["bash", str(NODE)], env=env, capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(out) == 4
    for i, line in enumerate(out):
        assert f"w{i}:" in line and f"CUDA_VISIBLE_DEVICES={i}" in line
        assert f"s6a_teacher_t07x4_s{i}of4 s6b_teacher_terse_s{i}of4" in line


def test_worker_is_v3_body_with_worker_isolation():
    w = WORKER.read_text()
    for frag in ('WID="${WORKER_ID:?set WORKER_ID}"', '/w${WID}"', 'NODE_CACHE="/tmp/kbmkbm_tel_${SLURM_JOB_ID}_w${WID}"',
                 'PORT=$((8000 + 10 * (SLURM_JOB_ID % 100) + WID))', '--gpu "${WID}"', 'TAU2_SAVE_TO="${CFG}_${SLURM_JOB_ID}_w${WID}"'):
        assert frag in w, frag
    assert "#SBATCH" not in w
    # the recycle block is byte-identical to v3's (tested there by tests/test_launchers_v2.py)
    blk = lambda s: s[s.index("# >>> client_recycle"):s.index("# <<< client_recycle")]
    assert blk(w) == blk(V3.read_text())
    ports = {8000 + 10 * (61450722 % 100) + wid for wid in range(4)}
    assert len(ports) == 4
