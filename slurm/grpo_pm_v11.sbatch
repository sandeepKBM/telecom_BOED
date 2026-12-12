#!/bin/bash
# [telecom_boed] v11 of grpo_pm.sbatch = v10 + safe defaults + preflight (v10 unchanged). Changes: SHIM default vllm031_v14 (v10 defaulted vllm031_v8, which has no DTensor
#   gather: FSDP2 + fused kernels fails); S5_FUSED_TEMP defaults to 1 (exported; v10 default config s5_grpo_smoke_mem_h uses fused kernels and asserts without it); preflight
#   (scripts/s5_preflight_v1.sh) refuses: fused kernels without S5_FUSED_TEMP=1, fused path with a shim lacking the DTensor gather, DATA rows < BATCH, CONFIG s5_grpo_split_a
#   with a training-run TAG (A is a sync-bytes baseline only; split configs also need the split entry, not this launcher); Perlmutter cupy overlay
#   ${CFS}/envs/cupy_overlay is FIRST on PYTHONPATH (warns if absent). Still main_ppo + agent_loops_tau2.yaml (v1 loop: errored episodes are NOT excluded here; the
#   exclusion path is in the split v5 launcher). v10 header follows.
# [telecom_boed] S5 v10 of grpo_pm.sbatch = v9 (unchanged) + EXTRA (space-separated hydra overrides, appended last) + S5_MEM_DIR=${OUT}/mem
#   + scripts/s5_mem_report.py -> ${OUT}/mem_report.md at the end + job_info lists the S5_* switches (S5_MEM_LOG, S5_FUSED_TEMP,
#   S5_DYN_SAMPLE/POOL/ROUNDS, S5_LORA_DEBUG) and md5s learn/grpo_sampling.py. Defaults: CONFIG s5_grpo_smoke_mem_h, SHIM vllm031_v8.
#   S5_* variables reach Ray workers through the job environment (sbatch --export=ALL,...). v9 header follows.
# [telecom_boed] S5 (v9 of grpo_pm.sbatch; v8 + TAU2_DATA_DIR = per-job copy of the clone data on node-local /tmp (v8 jobs passed the clone path: the guard SystemExit hung the rollout); v8: PACK (env pack unpacked to node-local /tmp), code snapshot to the node, version provenance from package metadata; v7: py-spy of vLLM EngineCore/Worker processes, SHIM default vllm031_v4; v6: SHIM knob, GPU utilization in the sampler, DEBUG=1 sets S5_TRACE/S5_LORA_DEBUG and py-spy dumps of ray workers every 5 min): basic GRPO (verl v0.9.1) on Perlmutter: 1 node x 4 A100-40GB, ray single node, tau2 telecom agent loop.
# Config: configs/verl/s5_grpo_basic.yaml (+ overrides below). Needs: DATA (task parquet/jsonl from scripts/s5_build_tasks.py), ADAPTER (dir from
# scripts/s5_prep_adapter.py), TAG. Knobs (--export): STEPS (20), BATCH (10 tasks), N (8 samples/task), MODEL (Qwen/Qwen3-8B snapshot via $SCRATCH/ddl/hf_cache),
#   TAU2_DATA_DIR (v9: not needed; the job copies ${CFS}/ext/tau2-bench/data to node-local /tmp).
# Smoke:  sbatch -q debug -t 00:30:00 --export=ALL,DATA=<smoke jsonl>,ADAPTER=...,TAG=smoke,STEPS=1,BATCH=2,N=2 telecom_boed/slurm/grpo_pm.sbatch
# Full:   sbatch -t 06:00:00 --export=ALL,DATA=...,ADAPTER=...,TAG=s5_grpo telecom_boed/slurm/grpo_pm.sbatch   (set -t from the smoke's step time)
# DRY_RUN=1 bash this-file prints the command and exits (no job, no GPU).
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -t 06:00:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH -J grpopm
#SBATCH -o telecom_boed/logs/%x-%j.out
#SBATCH -e telecom_boed/logs/%x-%j.err
set -euo pipefail
: "${DATA:?set DATA=<task parquet/jsonl> via --export}"
: "${ADAPTER:?set ADAPTER=<dropout-0 adapter dir> via --export}"
: "${TAG:?set TAG=<output name> via --export}"
CFS=/global/cfs/cdirs/m4431/kbmkbm
PY=${CFS}/envs/ddl-verl/bin/python
PKG=${CFS}/ddl/telecom_boed
CONFIG="${CONFIG:-s5_grpo_smoke_mem_h}"   # v3: verl config name under configs/verl
SHIM="${SHIM:-vllm031_v14}"   # v6: shim dir under shims/
STEPS="${STEPS:-20}"; BATCH="${BATCH:-10}"; N="${N:-8}"; MODEL="${MODEL:-Qwen/Qwen3-8B}"
OUT="${SCRATCH:-/pscratch/sd/k/kbmkbm}/ddl/telecom_boed/grpo/${TAG}"
export S5_FUSED_TEMP="${S5_FUSED_TEMP:-1}"   # v11: the default config uses fused kernels
source "${PKG}/scripts/s5_preflight_v1.sh"; s5_preflight "${PKG}" "${CONFIG}" "${TAG}" "${SHIM}" "${DATA}" "${BATCH}" python3 "${EXTRA:-}" || exit 2   # v11
if (( (BATCH * N) % 4 != 0 )); then echo "BATCH*N must be divisible by 4 GPUs" >&2; exit 2; fi
MODEL_DIR="${MODEL_DIR:-$(ls -d ${SCRATCH:-/pscratch/sd/k/kbmkbm}/ddl/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/* 2>/dev/null | head -n 1)}"  # v2: default = HF cache snapshot   # local snapshot dir of the base model (set when MODEL is a hub id: verl needs a path)
ARGS=(--config-path "${PKG}/configs/verl" --config-name "${CONFIG}"
  data.train_files="${DATA}" data.val_files="${DATA}" data.train_batch_size="${BATCH}"
  actor_rollout_ref.model.path="${MODEL_DIR:-${MODEL}}" actor_rollout_ref.model.lora_adapter_path="${ADAPTER}"
  actor_rollout_ref.actor.ppo_mini_batch_size="${BATCH}" actor_rollout_ref.rollout.n="${N}"
  actor_rollout_ref.rollout.agent.agent_loop_config_path="${PKG}/configs/verl/agent_loops_tau2.yaml"
  trainer.total_training_steps="${STEPS}" trainer.experiment_name="${TAG}" trainer.default_local_dir="${OUT}/ckpt"
  trainer.rollout_data_dir="${OUT}/rollouts" telecom_s5.episode_dir="${OUT}/episodes")
read -r -a _EXTRA <<< "${EXTRA:-}"; ARGS+=("${_EXTRA[@]}")   # v10
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "DRY_RUN grpo_pm: ${PY} -m verl.trainer.main_ppo ${ARGS[*]}"
  exit 0
fi
export HF_HOME="${SCRATCH}/ddl/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
NODE_CACHE="/tmp/kbmkbm_grpo_${SLURM_JOB_ID}"; mkdir -p "${NODE_CACHE}/home" "${NODE_CACHE}/tmp"
export HOME="${NODE_CACHE}/home" TMPDIR="${NODE_CACHE}/tmp" XDG_CACHE_HOME="${NODE_CACHE}/xdg" TRITON_CACHE_DIR="${NODE_CACHE}/triton" \
       TORCHINDUCTOR_CACHE_DIR="${NODE_CACHE}/inductor" RAY_TMPDIR="${NODE_CACHE}/ray"
trap 'rm -rf "${NODE_CACHE}"' EXIT
echo "[grpo] job_start=$(date -Is)"
ROOT="${CFS}"
if [[ -n "${PACK:-}" ]]; then  # v8: env pack -> node-local /tmp
  ROOT="${NODE_CACHE}/root"; mkdir -p "${ROOT}"; t0=$(date +%s)
  zstd -dc "${PACK}" | tar -C "${ROOT}" -xf -
  echo "[grpo] pack=$(basename "${PACK}") unpacked in $(( $(date +%s) - t0 )) s; tmp: $(df -h /tmp | tail -1 | tr -s ' ')"
fi
PY=${ROOT}/envs/ddl-verl/bin/python
cp -r "${CFS}/ext/tau2-bench/data" "${NODE_CACHE}/tau2_data"; export TAU2_DATA_DIR="${NODE_CACHE}/tau2_data"  # v9: outside the pinned clone
cp -r "${PKG}/src" "${NODE_CACHE}/pkgsrc"; cp -r "${PKG}/shims/${SHIM}" "${NODE_CACHE}/shim"  # v8: code snapshot
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 DO_NOT_TRACK=1 VLLM_USE_V1=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_DEBUG=WARN TAU2_DATA_DIR
# v2 (2026-11-17): ddl-verl lacks tau2 and 8 of its pure deps; tau2 src + a --no-deps side dir (envs/ddl-verl-tau2extra:
# addict cachebox deepdiff fastuuid litellm orderly-set tenacity toml, ddl-telecom versions) go AFTER our src; env pins untouched.
[[ -d "${CFS}/envs/cupy_overlay" ]] || echo "[grpo] WARN: ${CFS}/envs/cupy_overlay missing (cupy needed by the nccl checkpoint engine only)" >&2
export PYTHONPATH="${CFS}/envs/cupy_overlay:${NODE_CACHE}/shim:${NODE_CACHE}/pkgsrc:${ROOT}/ext/tau2-bench/src:${ROOT}/envs/ddl-verl-tau2extra:${ROOT}/src/verl-ddl${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${OUT}/mem" "${RAY_TMPDIR}"; export S5_MEM_DIR="${OUT}/mem"   # v10
{ # provenance
  echo "job=${SLURM_JOB_ID} node=$(hostname) pack=${PACK:-} shim=${SHIM} debug=${DEBUG:-0} config=${CONFIG} tag=${TAG} data=${DATA} adapter=${ADAPTER} steps=${STEPS} batch=${BATCH} n=${N}"
  echo "s5: mem_log=${S5_MEM_LOG:-0} fused_temp=${S5_FUSED_TEMP:-0} dyn=${S5_DYN_SAMPLE:-0} dyn_pool=${S5_DYN_POOL:-} dyn_rounds=${S5_DYN_ROUNDS:-2} lora_debug=${S5_LORA_DEBUG:-0} extra=${EXTRA:-}"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  "${PY}" -c "import importlib.metadata as m, importlib.util as u, sys; print(sys.executable, 'verl at', u.find_spec('verl').origin, *[f'{p} {m.version(p)}' for p in ('torch','vllm','verl','peft','transformers','ray')])"
  if [[ -n "${PACK:-}" ]]; then cat "${PACK}.sha256"; fi
  md5sum "${DATA}" "${ADAPTER}/adapter_model.safetensors" "${PKG}/configs/verl/${CONFIG}.yaml" "${PKG}/src/telecom_boed/learn/tau2_agent_loop.py" "${PKG}/src/telecom_boed/learn/tau2_episode.py" "${PKG}/src/telecom_boed/learn/grpo_sampling.py" "${PKG}/shims/${SHIM}/sitecustomize.py"
} 2>&1 | tee "${OUT}/job_info_${SLURM_JOB_ID}.txt"
echo "[grpo] start=$(date -Is)"
# v3: per-GPU memory every 10 s (index, used MiB, total MiB) for OOM diagnosis
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv,noheader -l 10 > "${OUT}/gpu_mem_${SLURM_JOB_ID}.csv" 2>&1 &
SAMPLER=$!
# v4: host memory used (MiB) every 10 s
( while sleep 10; do echo "$(date +%s),$(free -m | awk '/^Mem:/{print $3}')"; done ) > "${OUT}/host_mem_${SLURM_JOB_ID}.csv" 2>&1 &
HSAMPLER=$!
# v6: DEBUG=1 -> per-generate trace + LoRA-load logging + py-spy dumps of ray actors every 300 s
DUMPER=""
if [[ "${DEBUG:-0}" == "1" ]]; then
  export S5_TRACE=1 S5_LORA_DEBUG=1
  mkdir -p "${OUT}/pyspy"
  ( while sleep 300; do t=$(date +%H%M%S)
      for p in $(pgrep -u "$(id -u)" -f "ray::(AgentLoopWorker|TaskRunner|vLLMHttpServer)|VLLM::|EngineCore"); do
        "${ROOT}/envs/ddl-verl/bin/py-spy" dump --pid "$p" > "${OUT}/pyspy/${t}_${p}.txt" 2>&1 || true
      done; done ) &
  DUMPER=$!
fi
set +e
"${PY}" -m verl.trainer.main_ppo "${ARGS[@]}"; rc=$?
set -e
kill "${SAMPLER}" "${HSAMPLER}" ${DUMPER} 2>/dev/null || true
cp "${SLURM_SUBMIT_DIR}/telecom_boed/logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}".{out,err} "${OUT}/" 2>/dev/null || true   # v10: [s5mem] lines are in .err
python3 -I "${PKG}/scripts/s5_mem_report.py" "${OUT}" > "${OUT}/mem_report.md" 2>&1 || true   # v10
echo "[grpo] end=$(date -Is) rc=${rc}"
exit ${rc}
