#!/bin/bash
# [telecom_boed] nccl_p2p_probe_v1: on a 2-GPU allocation, stage the verl env pack (grpo_local_stage_v2.sh; /freespace or /dev/shm), print
# nvidia-smi topo, then run scripts/nccl_p2p_probe_v1.py with torchrun twice, 120 s cap each: default NCCL, then NCCL_P2P_DISABLE=1.
# NCCL_DEBUG=INFO lines naming the transport ("via P2P", "via SHM") are kept. /dev/shm staging is removed at exit.
# Usage: sbatch -w rlab6 --mincpus=8 --mem=48G -t 30 --gres=gpu:2 -o logs/ncclprobe-%j.out --wrap "bash scripts/nccl_p2p_probe_v1.sh"
set -uo pipefail
PKG=/common/users/ss5772/ddl/telecom_boed
if [[ -d /freespace/local && -w /freespace/local ]]; then LOCAL_BASE=/freespace/local/ss5772; else LOCAL_BASE=/dev/shm/ss5772
  trap 'rm -rf /dev/shm/ss5772' EXIT; fi
mkdir -p "${LOCAL_BASE}/tmp"; export LOCAL_BASE TMPDIR="${LOCAL_BASE}/tmp"
bash "${PKG}/scripts/grpo_local_stage_v2.sh" >/dev/null || { echo "[probe] staging failed" >&2; exit 4; }
PY=$(ls -d "${LOCAL_BASE}"/grpo_local/root_*/envs/ddl-verl/bin/python | head -1)
echo "[probe] node=$(hostname) py=${PY}"
nvidia-smi topo -m
export OMP_NUM_THREADS=1 NCCL_DEBUG=INFO
for p2p in "" 1; do
  echo "[probe] NCCL_P2P_DISABLE=${p2p:-unset}"
  NCCL_P2P_DISABLE="${p2p}" timeout -k 10 120 "${PY}" -m torch.distributed.run --standalone --nproc_per_node=2 "${PKG}/scripts/nccl_p2p_probe_v1.py" 2>&1 \
    | grep -E 'probe ok|via (P2P|SHM|NET)|NCCL WARN|Error' | sort -u | head -12
  echo "[probe] rc=${PIPESTATUS[0]}"
done
