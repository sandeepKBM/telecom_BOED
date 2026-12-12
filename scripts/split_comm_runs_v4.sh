#!/bin/bash
# [telecom_boed] split_comm_runs_v4 = split_comm_runs_v3 that also runs on nodes without /freespace and with a small /tmp quota (rlab6:
# 2 GB per user on /tmp and /var). Local base: /freespace/local/ss5772 if it has > 30 GB free, else /dev/shm/ss5772 (RAM-backed: request
# --mem for the job + ~20 GB of staged files). On /dev/shm the Ray temp dir also goes there (RAY_TMP_BASE) and the whole base is removed
# at exit, so no RAM stays used. Node scripts: split_b_node_v4.sh / split_a_node_v2.sh (launcher grpo_local_split_v13.sh, entry
# split_main_v8 for all four variants). Variants, settings and the list file are the same as v3.
# Usage: sbatch -w rlab6 --mincpus=24 --mem=140G -t 150 --gres=gpu:2 --wrap "bash scripts/split_comm_runs_v4.sh"
set -uo pipefail
PKG=/common/users/ss5772/ddl/telecom_boed
SHM=0
if [[ -d /freespace/local && -w /freespace/local && $(df -k --output=avail /freespace/local | tail -1) -gt 31457280 ]]; then
  LOCAL_BASE=/freespace/local/ss5772
elif [[ $(df -k --output=avail /dev/shm | tail -1) -gt 31457280 ]]; then
  LOCAL_BASE=/dev/shm/ss5772; SHM=1; export RAY_TMP_BASE=/dev/shm
else
  echo "[comm] no local base with > 30 GB free; stop" >&2; exit 3
fi
mkdir -p "${LOCAL_BASE}/tmp" || exit 2; export LOCAL_BASE TMPDIR="${LOCAL_BASE}/tmp"  # pip/staging temp files stay off a quota-limited /tmp
[[ "${SHM}" == 1 ]] && trap 'rm -rf "${LOCAL_BASE}" /dev/shm/ss5772_r* 2>/dev/null' EXIT
echo "[comm] node=$(hostname) LOCAL_BASE=${LOCAL_BASE} shm=${SHM} $(df -h "${LOCAL_BASE}" | tail -1 | tr -s " ")"
probe="${LOCAL_BASE}/.quota_probe_$$"
if ! fallocate -l 30G "${probe}" 2>/dev/null; then rm -f "${probe}"; echo "[comm] ${LOCAL_BASE}: cannot reserve 30 GB (quota or space); stop" >&2; exit 3; fi
rm -f "${probe}"
SMOKE="${PKG}/results/grpo_tasks/smoke/s5_smoke.jsonl"
LIST="${PKG}/results/grpo_local/split_comm_runs_$(date +%Y%m%d_%H%M%S).txt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
EXTRA_S14='actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.offload_policy=true actor_rollout_ref.actor.fsdp_config.forward_prefetch=true +telecom_s5.user_temperature=0.7 actor_rollout_ref.rollout.gpu_memory_utilization=0.70 actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512'
latest() { ls -d "${PKG}"/results/grpo_local/local_smoke_split_[ab]_* 2>/dev/null | sed -E "s|.*_([0-9]{8}_[0-9]{6})$|\1 &|" | sort | tail -1 | cut -d" " -f2; }
for v in native fp8 every2 armA; do
  dt=""; ev=1; node_sh="${PKG}/scripts/split_b_node_v4.sh"
  [[ "${v}" == fp8 ]] && dt=fp8
  [[ "${v}" == every2 ]] && ev=2
  [[ "${v}" == armA ]] && node_sh="${PKG}/scripts/split_a_node_v2.sh"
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
