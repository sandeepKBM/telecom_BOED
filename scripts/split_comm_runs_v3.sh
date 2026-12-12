#!/bin/bash
# [telecom_boed] split_comm_runs_v3 = split_comm_runs_v2 + arm A (merged full sync, scripts/split_a_node_v1.sh: entry split_main_v8, which
# drops the tied lm_head.weight alias) as the 4th variant, so the byte baseline runs in the same job as the three arm B variants.
# Variants, one after another, same node and settings (the split 14 command): native, fp8 (S5_SYNC_DTYPE=fp8), every2 (S5_SYNC_EVERY=2),
# armA. A failed variant does not stop the next. Stops before any variant if the local base has < 30 GB free (rlab6 /tmp: ~2 GB user quota).
# List of (variant, rc, results dir) -> results/grpo_local/split_comm_runs_<stamp>.txt.
# Usage: sbatch --exclude=<nodes without 30 GB node-local disk> --mincpus=24 --mem=64G -t 150 --gres=gpu:2 --wrap "bash scripts/split_comm_runs_v3.sh"
set -uo pipefail
PKG=/common/users/ss5772/ddl/telecom_boed
if [[ -d /freespace/local && -w /freespace/local && $(df -k --output=avail /freespace/local | tail -1) -gt 31457280 ]]; then LOCAL_BASE=/freespace/local/ss5772; else LOCAL_BASE=/tmp/ss5772; fi
mkdir -p "${LOCAL_BASE}" || exit 2; export LOCAL_BASE
echo "[comm] node=$(hostname) LOCAL_BASE=${LOCAL_BASE} $(df -h "${LOCAL_BASE}" | tail -1 | tr -s " ")"
probe="${LOCAL_BASE}/.quota_probe_$$"
if ! fallocate -l 30G "${probe}" 2>/dev/null; then rm -f "${probe}"; echo "[comm] ${LOCAL_BASE}: cannot reserve 30 GB (quota or space); stop" >&2; exit 3; fi
rm -f "${probe}"
SMOKE="${PKG}/results/grpo_tasks/smoke/s5_smoke.jsonl"
LIST="${PKG}/results/grpo_local/split_comm_runs_$(date +%Y%m%d_%H%M%S).txt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
EXTRA_S14='actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.offload_policy=true actor_rollout_ref.actor.fsdp_config.forward_prefetch=true +telecom_s5.user_temperature=0.7 actor_rollout_ref.rollout.gpu_memory_utilization=0.70 actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512'
latest() { ls -d "${PKG}"/results/grpo_local/local_smoke_split_[ab]_* 2>/dev/null | sort -t_ -k5 | tail -1; }
for v in native fp8 every2 armA; do
  dt=""; ev=1; node_sh="${PKG}/scripts/split_b_node_v3.sh"
  [[ "${v}" == fp8 ]] && dt=fp8
  [[ "${v}" == every2 ]] && ev=2
  [[ "${v}" == armA ]] && node_sh="${PKG}/scripts/split_a_node_v1.sh"
  before=$(latest)
  env RAY_CPUS=24 STEPS=3 BATCH=4 N=4 TP=1 LAYERED=false AGENT_WORKERS=2 DATA="${SMOKE}" S5_MEM_LOG=1 S5_FUSED_TEMP=1 S5_LORA_DEBUG=1 \
    S5_DYN_SAMPLE=1 S5_DYN_POOL="${SMOKE}" S5_DYN_ROUNDS=1 S5_DEBUG_REWARD=alt S5_SYNC_DTYPE="${dt}" S5_SYNC_EVERY="${ev}" EXTRA="${EXTRA_S14}" \
    bash "${node_sh}"
  rc=$?
  after=$(latest)
  [[ "${after}" == "${before}" ]] && after="-"
  echo "${v} rc=${rc} ${after}" | tee -a "${LIST}"
done
echo "list: ${LIST}"
