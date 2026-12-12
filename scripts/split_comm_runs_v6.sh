#!/bin/bash
# v6 = v5 + the pack from rlab1 node-local disk over the campus network (PACK_REMOTE default rlab1:/freespace/local/ss5772/grpo_local/packs/...; in job
# 1545649 the Perlmutter scp ran at ~0.4 MB/s and staging used the whole 2 h 30 min) + a 20 min cap on staging. v5 header follows.
# [telecom_boed] split_comm_runs_v5 = split_comm_runs_v4 with:
# * per-variant time cap VAR_MIN (default 30 min): each variant runs in its own session (setsid); at the cap its whole process group gets TERM,
#   then KILL, then any process still running from the staged env (cmdline under ${LOCAL_BASE}/grpo_local/root_) is killed, so the next variant
#   starts on free GPUs. Reason: in job 1545467 the fp8 variant sat 2 h 19 min with both GPUs at 100% and no [s5sync] line, and used the whole job.
# * order native, every2, armA, fp8 (fp8 last: the variant that stalled; a stall there no longer blocks the others).
# * staging once before the variants (grpo_local_stage_v2.sh); stop if it fails (in 1545467 the first staging failed with
#   "scp: open local .../packs/: No such file or directory" and the native variant was lost).
# The list line gets "capped" when the cap fired. Everything else (settings, node scripts, list file) as v4.
# Usage: sbatch -w <node> --mincpus=24 --mem=140G -t 150 --gres=gpu:2 --wrap "bash scripts/split_comm_runs_v5.sh"
set -uo pipefail
PKG=/common/users/ss5772/ddl/telecom_boed
VAR_MIN="${VAR_MIN:-30}"
SHM=0
if [[ -d /freespace/local && -w /freespace/local && $(df -k --output=avail /freespace/local | tail -1) -gt 31457280 ]]; then
  LOCAL_BASE=/freespace/local/ss5772
elif [[ $(df -k --output=avail /dev/shm | tail -1) -gt 31457280 || -f /dev/shm/ss5772/grpo_local/packs/ddl-verl-env-20261128.tar.zst.ok ]]; then
  LOCAL_BASE=/dev/shm/ss5772; SHM=1; export RAY_TMP_BASE=/dev/shm
else
  echo "[comm] no local base with > 30 GB free; stop" >&2; exit 3
fi
mkdir -p "${LOCAL_BASE}/tmp" || exit 2; export LOCAL_BASE TMPDIR="${LOCAL_BASE}/tmp"
[[ "${SHM}" == 1 ]] && trap 'rm -rf "${LOCAL_BASE}" /dev/shm/ss5772_r* 2>/dev/null' EXIT
echo "[comm] node=$(hostname) LOCAL_BASE=${LOCAL_BASE} shm=${SHM} var_min=${VAR_MIN} $(df -h "${LOCAL_BASE}" | tail -1 | tr -s " ")"
export PACK_REMOTE="${PACK_REMOTE:-rlab1:/freespace/local/ss5772/grpo_local/packs/ddl-verl-env-20261128.tar.zst}"
timeout -k 30 1200 bash "${PKG}/scripts/grpo_local_stage_v2.sh" >/dev/null || { echo "[comm] staging failed; stop" >&2; exit 4; }
SMOKE="${PKG}/results/grpo_tasks/smoke/s5_smoke.jsonl"
LIST="${PKG}/results/grpo_local/split_comm_runs_$(date +%Y%m%d_%H%M%S).txt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
EXTRA_S14='actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.offload_policy=true actor_rollout_ref.actor.fsdp_config.forward_prefetch=true +telecom_s5.user_temperature=0.7 actor_rollout_ref.rollout.gpu_memory_utilization=0.70 actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512'
latest() { ls -d "${PKG}"/results/grpo_local/local_smoke_split_[ab]_* 2>/dev/null | sed -E "s|.*_([0-9]{8}_[0-9]{6})$|\1 &|" | sort | tail -1 | cut -d" " -f2; }
for v in native every2 armA fp8; do
  dt=""; ev=1; node_sh="${PKG}/scripts/split_b_node_v4.sh"
  [[ "${v}" == fp8 ]] && dt=fp8
  [[ "${v}" == every2 ]] && ev=2
  [[ "${v}" == armA ]] && node_sh="${PKG}/scripts/split_a_node_v2.sh"
  before=$(latest)
  setsid env RAY_CPUS=24 STEPS=3 BATCH=4 N=4 TP=1 LAYERED=false AGENT_WORKERS=2 DATA="${SMOKE}" S5_MEM_LOG=1 S5_FUSED_TEMP=1 S5_LORA_DEBUG=1 \
    S5_DYN_SAMPLE=1 S5_DYN_POOL="${SMOKE}" S5_DYN_ROUNDS=1 S5_DEBUG_REWARD=alt S5_SYNC_DTYPE="${dt}" S5_SYNC_EVERY="${ev}" EXTRA="${EXTRA_S14}" \
    bash "${node_sh}" &
  pid=$!; capped=""; t_end=$(( $(date +%s) + VAR_MIN * 60 ))
  while kill -0 "${pid}" 2>/dev/null; do
    if (( $(date +%s) >= t_end )); then
      capped=" capped"; echo "[comm] ${v}: ${VAR_MIN} min cap reached; stopping its process group" >&2
      kill -TERM -- "-${pid}" 2>/dev/null; sleep 30; kill -KILL -- "-${pid}" 2>/dev/null
      pkill -KILL -u "$(id -u)" -f "${LOCAL_BASE}/grpo_local/root_" 2>/dev/null; sleep 10
      break
    fi
    sleep 15
  done
  wait "${pid}" 2>/dev/null; rc=$?
  after=$(latest)
  [[ "${after}" == "${before}" ]] && after="-"
  echo "${v} rc=${rc}${capped} ${after}" | tee -a "${LIST}"
done
echo "list: ${LIST}"
