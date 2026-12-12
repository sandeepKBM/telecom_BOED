#!/bin/bash
# v2 = v1 with offload_policy=false: v1 (job 1546578) had FSDP2 CPU param offload on (copied from split_comm EXTRA_S14), so "After FSDP" was 0.00 GB in both variants and the memory comparison said nothing. v1 header follows.
# [telecom_boed] fsdp_size_smoke_v1: does the split GRPO path run with the trainer weights NOT sharded (fsdp_size=1: every trainer GPU holds the
# full model, DDP-like) and what does it cost in memory? Two variants on 3 GPUs (NTRAIN=2 trainer + NROLL=1 rollout), Qwen3-1.7B + SFT v2 adapter,
# arm B native adapter sync, 3 steps of 4 x 4, debug reward alt (local_smoke tag):
#   shard   = default fsdp_size -1 (base sharded over the 2 trainer GPUs)
#   noshard = + actor_rollout_ref.actor.fsdp_config.fsdp_size=1
# Pass per variant: rc 0, 4 [s5sync] lines, grad_norm > 0; compare "After FSDP, memory allocated" and the [s5mem] update peaks.
# Same staging, caps and settings as split_comm_runs_v6.sh (rlab1 pack source, /dev/shm fallback, 30 min cap per variant), plus
# NCCL_P2P_DISABLE=1 (rlab6 NCCL P2P hangs; probe 2026-12-02). User request 2026-12-02 "do a smoke and try out in local".
# Usage: sbatch -w rlab6 --mincpus=24 --mem=120G -t 90 --gres=gpu:3 -o logs/fsdpsmoke-%j.out --wrap "bash scripts/fsdp_size_smoke_v2.sh"
set -uo pipefail
PKG=/common/users/ss5772/ddl/telecom_boed
VAR_MIN="${VAR_MIN:-30}"
SHM=0
if [[ -d /freespace/local && -w /freespace/local && $(df -k --output=avail /freespace/local | tail -1) -gt 31457280 ]]; then
  LOCAL_BASE=/freespace/local/ss5772
elif [[ $(df -k --output=avail /dev/shm | tail -1) -gt 31457280 || -f /dev/shm/ss5772/grpo_local/packs/ddl-verl-env-20261128.tar.zst.ok ]]; then
  LOCAL_BASE=/dev/shm/ss5772; SHM=1; export RAY_TMP_BASE=/dev/shm
else
  echo "[fsdp] no local base with > 30 GB free; stop" >&2; exit 3
fi
mkdir -p "${LOCAL_BASE}/tmp" || exit 2; export LOCAL_BASE TMPDIR="${LOCAL_BASE}/tmp"
[[ "${SHM}" == 1 ]] && trap 'rm -rf "${LOCAL_BASE}" /dev/shm/ss5772_r* 2>/dev/null' EXIT
export NCCL_P2P_DISABLE=1
echo "[fsdp] node=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-} LOCAL_BASE=${LOCAL_BASE} shm=${SHM} var_min=${VAR_MIN}"
export PACK_REMOTE="${PACK_REMOTE:-rlab1:/freespace/local/ss5772/grpo_local/packs/ddl-verl-env-20261128.tar.zst}"
timeout -k 30 1200 bash "${PKG}/scripts/grpo_local_stage_v2.sh" >/dev/null || { echo "[fsdp] staging failed; stop" >&2; exit 4; }
SMOKE="${PKG}/results/grpo_tasks/smoke/s5_smoke.jsonl"
LIST="${PKG}/results/grpo_local/fsdp_size_smoke_$(date +%Y%m%d_%H%M%S).txt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
EXTRA_S14='actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.forward_prefetch=true +telecom_s5.user_temperature=0.7 actor_rollout_ref.rollout.gpu_memory_utilization=0.70 actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512'
latest() { ls -d "${PKG}"/results/grpo_local/local_smoke_split_b_* 2>/dev/null | sed -E "s|.*_([0-9]{8}_[0-9]{6})$|\1 &|" | sort | tail -1 | cut -d" " -f2; }
for v in shard noshard; do
  ex="${EXTRA_S14}"; [[ "${v}" == noshard ]] && ex="${ex} actor_rollout_ref.actor.fsdp_config.fsdp_size=1"
  before=$(latest)
  setsid env NTRAIN=2 NROLL=1 RAY_CPUS=24 STEPS=3 BATCH=4 N=4 TP=1 LAYERED=false AGENT_WORKERS=2 DATA="${SMOKE}" S5_MEM_LOG=1 S5_FUSED_TEMP=1 S5_LORA_DEBUG=1 \
    S5_DYN_SAMPLE=1 S5_DYN_POOL="${SMOKE}" S5_DYN_ROUNDS=1 S5_DEBUG_REWARD=alt S5_SYNC_DTYPE="" S5_SYNC_EVERY=1 EXTRA="${ex}" \
    bash "${PKG}/scripts/split_b_node_v4.sh" &
  pid=$!; capped=""; t_end=$(( $(date +%s) + VAR_MIN * 60 ))
  while kill -0 "${pid}" 2>/dev/null; do
    if (( $(date +%s) >= t_end )); then
      capped=" capped"; echo "[fsdp] ${v}: ${VAR_MIN} min cap reached; stopping its process group" >&2
      kill -TERM -- "-${pid}" 2>/dev/null; sleep 30; kill -KILL -- "-${pid}" 2>/dev/null
      pkill -KILL -u "$(id -u)" -f "${LOCAL_BASE}/grpo_local/root_" 2>/dev/null; sleep 10
      break
    fi
    sleep 15
  done
  wait "${pid}" 2>/dev/null; rc=$?
  after=$(latest); [[ "${after}" == "${before}" ]] && after="-"
  echo "${v} rc=${rc}${capped} ${after}" | tee -a "${LIST}"
done
echo "list: ${LIST}"
