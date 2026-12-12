#!/bin/bash
# split_a_node_v2 = split_a_node_v1 with launcher grpo_local_split_v13.sh (Ray temp base from RAY_TMP_BASE). v1 header follows.
# split_a_node_v1 = split_b_node_v3 for arm A (merged full sync, config s5_grpo_split_a, TAG local_smoke_split_a, launcher grpo_local_split_v12.sh). split_b_node_v3 header follows.
# v3 = v2 with LOCAL_BASE (default /freespace/local/ss5772) for staging, the cupy overlay and the launcher (grpo_local_split_v11.sh). v2 header follows.
# v2: runs slurm/grpo_local_split_v10.sh. v1 header follows.
# split_b_node_v1 = split_ab_node_v9 with arm B only (adapter sync, config s5_grpo_split_b, launcher grpo_local_split_v9.sh). Arm A
# (merged sync) fails on Qwen3-1.7B tied embeddings (lm_head sent, embed_tokens not); it is the byte baseline only. v9 header follows.
# v9: runs slurm/grpo_local_split_ab_v9.sh. v8 header follows.
# v8: runs slurm/grpo_local_split_ab_v9.sh. v7 header follows.
# v7: runs slurm/grpo_local_split_ab_v9.sh. v6 header follows.
# v6: runs slurm/grpo_local_split_ab_v6.sh. v5 header follows.
# v5: runs slurm/grpo_local_split_ab_v6.sh. v4: as v3 but runs slurm/grpo_local_split_ab_v6.sh. Extra optional knobs: S5_SYNC_DTYPE=fp8, S5_SYNC_EVERY=k (see lora_ckpt_sync_v2.py).
# [telecom_boed] Split-GRPO A/B local test on a fresh rlab/ilab node: stage the pack (scripts/grpo_local_stage_v1.sh), put cupy
# (needed by verl's NCCL checkpoint engine; missing from the pack) into a node-local overlay, check cupy + its NCCL binding on the
# GPU, then run slurm/grpo_local_split_ab_v6.sh with CUPY_DIR set. All other knobs pass through the environment.
# Usage: cdx-agent --run --detach --gpus 2 ... -- env <knobs> bash scripts/split_ab_node_v4.sh
set -euo pipefail
eval "$(bash /common/users/ss5772/ddl/telecom_boed/scripts/grpo_local_stage_v2.sh)"
export ROOT HF_HOME MODEL_DIR ADAPTER
PY="${ROOT}/envs/ddl-verl/bin/python"
LOCAL_BASE="${LOCAL_BASE:-/freespace/local/ss5772}"; export LOCAL_BASE; CUPY_DIR="${LOCAL_BASE}/grpo_local/cupy_overlay"
if [[ ! -f "${CUPY_DIR}/.ok" ]]; then
  mkdir -p "${CUPY_DIR}"
  PIP_CACHE_DIR="${LOCAL_BASE}/grpo_local/pip_cache" "${PY}" -m pip install --no-deps --target "${CUPY_DIR}" cupy-cuda13x fastrlock
  touch "${CUPY_DIR}/.ok"
fi
export CUPY_DIR
PYTHONPATH="${CUPY_DIR}:${ROOT}/src/verl-ddl" "${PY}" -c "import torch, cupy, cupy.cuda.nccl as n; x = cupy.zeros(4); print('cupy', cupy.__version__, 'nccl', n.get_version(), 'ok', float(x.sum()))"
CONFIG=s5_grpo_split_a TAG=local_smoke_split_a bash /common/users/ss5772/ddl/telecom_boed/slurm/grpo_local_split_v13.sh
