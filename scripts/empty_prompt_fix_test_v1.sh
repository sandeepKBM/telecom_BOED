#!/bin/bash
# [telecom_boed] empty_prompt_fix_test_v1: checks for tau2_agent_loop_v4 (empty-prompt guard; agent_loops_tau2_v5.yaml), on 3 GPUs of one node.
# 1. Hydra: a key given twice in the overrides -> the last value wins (the launchers put EXTRA after their own agent_loop_config_path).
# 2. pytest tests/test_agent_loop_v4_empty.py with the pack python, and that verl's AgentLoopOutput accepts attribute assignment.
# 3. One split smoke as fsdp_size_smoke_v2 "shard" (NTRAIN=2, NROLL=1, 3 steps 4 x 4, debug reward alt) with EXTRA
#    actor_rollout_ref.rollout.agent.agent_loop_config_path=<v5 yaml>; pass = rc 0 and the v5 path in the config dump.
# The bug itself is random (customer stops in its first message; 2 of 4 smokes); step 3 may or may not hit it. Step 2 covers the case.
# Usage: sbatch -w <node> --mincpus=24 --mem=120G -t 60 --gres=gpu:3 -o logs/emptyfix-%j.out --wrap "bash scripts/empty_prompt_fix_test_v1.sh"
set -uo pipefail
PKG=/common/users/ss5772/ddl/telecom_boed
VAR_MIN="${VAR_MIN:-30}"
SHM=0
if [[ -d /freespace/local && -w /freespace/local && $(df -k --output=avail /freespace/local | tail -1) -gt 31457280 ]]; then
  LOCAL_BASE=/freespace/local/ss5772
elif [[ $(df -k --output=avail /dev/shm | tail -1) -gt 31457280 || -f /dev/shm/ss5772/grpo_local/packs/ddl-verl-env-20261128.tar.zst.ok ]]; then
  LOCAL_BASE=/dev/shm/ss5772; SHM=1; export RAY_TMP_BASE=/dev/shm
else
  echo "[emptyfix] no local base with > 30 GB free; stop" >&2; exit 3
fi
mkdir -p "${LOCAL_BASE}/tmp" || exit 2; export LOCAL_BASE TMPDIR="${LOCAL_BASE}/tmp"
[[ "${SHM}" == 1 ]] && trap 'rm -rf "${LOCAL_BASE}" /dev/shm/ss5772_r* 2>/dev/null' EXIT
export NCCL_P2P_DISABLE=1
echo "[emptyfix] node=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-} LOCAL_BASE=${LOCAL_BASE} shm=${SHM} var_min=${VAR_MIN}"
export PACK_REMOTE="${PACK_REMOTE:-rlab1:/freespace/local/ss5772/grpo_local/packs/ddl-verl-env-20261128.tar.zst}"
timeout -k 30 1200 bash "${PKG}/scripts/grpo_local_stage_v2.sh" >/dev/null || { echo "[emptyfix] staging failed; stop" >&2; exit 4; }
SMOKE="${PKG}/results/grpo_tasks/smoke/s5_smoke.jsonl"
LIST="${PKG}/results/grpo_local/empty_prompt_fix_$(date +%Y%m%d_%H%M%S).txt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
EXTRA_S14='actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.offload_policy=false actor_rollout_ref.actor.fsdp_config.forward_prefetch=true +telecom_s5.user_temperature=0.7 actor_rollout_ref.rollout.gpu_memory_utilization=0.70 actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512'
latest() { ls -d "${PKG}"/results/grpo_local/local_smoke_split_b_* 2>/dev/null | sed -E "s|.*_([0-9]{8}_[0-9]{6})$|\1 &|" | sort | tail -1 | cut -d" " -f2; }
PY=$(ls -d "${LOCAL_BASE}"/grpo_local/root_*/envs/ddl-verl/bin/python | head -1); VERL=$(ls -d "${LOCAL_BASE}"/grpo_local/root_*/src/verl-ddl | head -1)
HY="${TMPDIR}/hy_$$"; mkdir -p "${HY}"; printf 'a:\n  b: 1\n' > "${HY}/c.yaml"
"${PY}" -I -c "
import hydra, sys
from hydra import compose, initialize_config_dir
with initialize_config_dir(config_dir='${HY}', version_base=None):
    c = compose('c', overrides=['a.b=1', 'a.b=2'])
print('[emptyfix] hydra', hydra.__version__, 'duplicate override -> a.b =', c.a.b, 'PASS' if c.a.b == 2 else 'FAIL')
" 2>&1 | tail -3
PYTHONPATH="${PKG}/src:${VERL}" "${PY}" -m pytest -q -p no:cacheprovider "${PKG}/tests/test_agent_loop_v4_empty.py" 2>&1 | tail -5
PYTHONPATH="${PKG}/src:${VERL}" "${PY}" -c "
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, AgentLoopMetrics
o = AgentLoopOutput(prompt_ids=[], response_ids=[1], response_mask=[0], num_turns=2, metrics=AgentLoopMetrics())
o.prompt_ids = [0]; o.response_mask = [0]
print('[emptyfix] AgentLoopOutput assignment ok', o.prompt_ids)
" 2>&1 | tail -2
for v in shard; do
  ex="${EXTRA_S14} actor_rollout_ref.rollout.agent.agent_loop_config_path=${PKG}/configs/verl/agent_loops_tau2_v5.yaml"
  before=$(latest)
  setsid env NTRAIN=2 NROLL=1 RAY_CPUS=24 STEPS=3 BATCH=4 N=4 TP=1 LAYERED=false AGENT_WORKERS=2 DATA="${SMOKE}" S5_MEM_LOG=1 S5_FUSED_TEMP=1 S5_LORA_DEBUG=1 \
    S5_DYN_SAMPLE=1 S5_DYN_POOL="${SMOKE}" S5_DYN_ROUNDS=1 S5_DEBUG_REWARD=alt S5_SYNC_DTYPE="" S5_SYNC_EVERY=1 EXTRA="${ex}" \
    bash "${PKG}/scripts/split_b_node_v4.sh" &
  pid=$!; capped=""; t_end=$(( $(date +%s) + VAR_MIN * 60 ))
  while kill -0 "${pid}" 2>/dev/null; do
    if (( $(date +%s) >= t_end )); then
      capped=" capped"; echo "[emptyfix] ${v}: ${VAR_MIN} min cap reached; stopping its process group" >&2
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
