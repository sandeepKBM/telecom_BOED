#!/bin/bash
# v2 = v1 on any node: LOCAL_BASE = /freespace/local/ss5772 when /freespace/local is writable, else /tmp/ss5772; runs split_b_node_v3.sh. v1 header follows.
# [telecom_boed] split_comm_runs_v1: the adapter-sync communication comparison, arm B only, in ONE job on one node so every variant has the
# same node, GPUs, staged pack and caches. Variants run one after another: native (bf16 adapter push every step), fp8 (S5_SYNC_DTYPE=fp8),
# every2 (S5_SYNC_EVERY=2). Every other setting is the split 14 command (.cdx/runs/20261201T155356-splitb14-3202335/job.sh): Qwen3-1.7B +
# fresh LoRA, STEPS=3 BATCH=4 N=4, FSDP2 + offload_policy + forward_prefetch, user temperature 0.7, debug reward alt, dynamic sampling on the
# 20-row smoke file. A failed variant does not stop the next one. Each variant writes its own results/grpo_local/local_smoke_split_b_<stamp>/;
# the list of those dirs goes to results/grpo_local/split_comm_runs_<stamp>.txt (variant, rc, dir).
# Usage: sbatch -w rlab1 --mincpus=24 --mem=96G -t 120 --gres=gpu:4500_ada:2 --wrap "bash scripts/split_comm_runs_v1.sh"
set -uo pipefail
PKG=/common/users/ss5772/ddl/telecom_boed
if [[ -d /freespace/local && -w /freespace/local && $(df -k --output=avail /freespace/local | tail -1) -gt 31457280 ]]; then LOCAL_BASE=/freespace/local/ss5772; else LOCAL_BASE=/tmp/ss5772; fi
mkdir -p "${LOCAL_BASE}" || exit 2; export LOCAL_BASE; echo "[comm] node=$(hostname) LOCAL_BASE=${LOCAL_BASE} $(df -h "${LOCAL_BASE}" | tail -1 | tr -s " ")"
SMOKE="${PKG}/results/grpo_tasks/smoke/s5_smoke.jsonl"
LIST="${PKG}/results/grpo_local/split_comm_runs_$(date +%Y%m%d_%H%M%S).txt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
EXTRA_S14='actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.offload_policy=true actor_rollout_ref.actor.fsdp_config.forward_prefetch=true +telecom_s5.user_temperature=0.7 actor_rollout_ref.rollout.gpu_memory_utilization=0.70 actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512'
for v in native fp8 every2; do
  dt=""; ev=1
  [[ "${v}" == fp8 ]] && dt=fp8
  [[ "${v}" == every2 ]] && ev=2
  before=$(ls -d "${PKG}"/results/grpo_local/local_smoke_split_b_* 2>/dev/null | sort | tail -1)
  env RAY_CPUS=24 STEPS=3 BATCH=4 N=4 TP=1 LAYERED=false AGENT_WORKERS=2 DATA="${SMOKE}" S5_MEM_LOG=1 S5_FUSED_TEMP=1 S5_LORA_DEBUG=1 \
    S5_DYN_SAMPLE=1 S5_DYN_POOL="${SMOKE}" S5_DYN_ROUNDS=1 S5_DEBUG_REWARD=alt S5_SYNC_DTYPE="${dt}" S5_SYNC_EVERY="${ev}" EXTRA="${EXTRA_S14}" \
    bash "${PKG}/scripts/split_b_node_v3.sh"
  rc=$?
  after=$(ls -d "${PKG}"/results/grpo_local/local_smoke_split_b_* 2>/dev/null | sort | tail -1)
  [[ "${after}" == "${before}" ]] && after="-"
  echo "${v} rc=${rc} ${after}" | tee -a "${LIST}"
done
echo "list: ${LIST}"
