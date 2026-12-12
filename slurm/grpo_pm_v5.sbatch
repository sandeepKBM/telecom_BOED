#!/bin/bash
# [telecom_boed] S5 (v5 of grpo_pm.sbatch; v4 + shims/vllm031 first on PYTHONPATH: vLLM 0.31 renamed WeightsMapper.get_unstacked_mapper): basic GRPO (verl v0.9.1) on Perlmutter: 1 node x 4 A100-40GB, ray single node, tau2 telecom agent loop.
# Config: configs/verl/s5_grpo_basic.yaml (+ overrides below). Needs: DATA (task parquet/jsonl from scripts/s5_build_tasks.py), ADAPTER (dir from
# scripts/s5_prep_adapter.py), TAG. Knobs (--export): STEPS (20), BATCH (10 tasks), N (8 samples/task), MODEL (Qwen/Qwen3-8B snapshot via $SCRATCH/ddl/hf_cache),
#   TAU2_DATA_DIR (REQUIRED: tau2 telecom data dir outside the pinned clone).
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
CONFIG="${CONFIG:-s5_grpo_basic}"   # v3: verl config name under configs/verl
STEPS="${STEPS:-20}"; BATCH="${BATCH:-10}"; N="${N:-8}"; MODEL="${MODEL:-Qwen/Qwen3-8B}"
OUT="${SCRATCH:-/pscratch/sd/k/kbmkbm}/ddl/telecom_boed/grpo/${TAG}"
if (( (BATCH * N) % 4 != 0 )); then echo "BATCH*N must be divisible by 4 GPUs" >&2; exit 2; fi
MODEL_DIR="${MODEL_DIR:-$(ls -d ${SCRATCH:-/pscratch/sd/k/kbmkbm}/ddl/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/* 2>/dev/null | head -n 1)}"  # v2: default = HF cache snapshot   # local snapshot dir of the base model (set when MODEL is a hub id: verl needs a path)
ARGS=(--config-path "${PKG}/configs/verl" --config-name "${CONFIG}"
  data.train_files="${DATA}" data.val_files="${DATA}" data.train_batch_size="${BATCH}"
  actor_rollout_ref.model.path="${MODEL_DIR:-${MODEL}}" actor_rollout_ref.model.lora_adapter_path="${ADAPTER}"
  actor_rollout_ref.actor.ppo_mini_batch_size="${BATCH}" actor_rollout_ref.rollout.n="${N}"
  actor_rollout_ref.rollout.agent.agent_loop_config_path="${PKG}/configs/verl/agent_loops_tau2.yaml"
  trainer.total_training_steps="${STEPS}" trainer.experiment_name="${TAG}" trainer.default_local_dir="${OUT}/ckpt"
  trainer.rollout_data_dir="${OUT}/rollouts" telecom_s5.episode_dir="${OUT}/episodes")
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "DRY_RUN grpo_pm: ${PY} -m verl.trainer.main_ppo ${ARGS[*]}"
  exit 0
fi
: "${TAU2_DATA_DIR:?set TAU2_DATA_DIR via --export}"
export HF_HOME="${SCRATCH}/ddl/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
NODE_CACHE="/tmp/kbmkbm_grpo_${SLURM_JOB_ID}"; mkdir -p "${NODE_CACHE}/home" "${NODE_CACHE}/tmp"
export HOME="${NODE_CACHE}/home" TMPDIR="${NODE_CACHE}/tmp" XDG_CACHE_HOME="${NODE_CACHE}/xdg" TRITON_CACHE_DIR="${NODE_CACHE}/triton" \
       TORCHINDUCTOR_CACHE_DIR="${NODE_CACHE}/inductor" RAY_TMPDIR="${NODE_CACHE}/ray"
trap 'rm -rf "${NODE_CACHE}"' EXIT
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 DO_NOT_TRACK=1 VLLM_USE_V1=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_DEBUG=WARN TAU2_DATA_DIR
# v2 (2026-11-17): ddl-verl lacks tau2 and 8 of its pure deps; tau2 src + a --no-deps side dir (envs/ddl-verl-tau2extra:
# addict cachebox deepdiff fastuuid litellm orderly-set tenacity toml, ddl-telecom versions) go AFTER our src; env pins untouched.
export PYTHONPATH="${PKG}/shims/vllm031:${PKG}/src:${CFS}/ext/tau2-bench/src:${CFS}/envs/ddl-verl-tau2extra${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${OUT}" "${RAY_TMPDIR}"
{ # provenance
  echo "job=${SLURM_JOB_ID} node=$(hostname) config=${CONFIG} tag=${TAG} data=${DATA} adapter=${ADAPTER} steps=${STEPS} batch=${BATCH} n=${N}"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  "${PY}" -c "import torch,vllm,verl,peft;print('torch',torch.__version__,'vllm',vllm.__version__,'peft',peft.__version__)"
  md5sum "${DATA}" "${ADAPTER}/adapter_model.safetensors" "${PKG}/configs/verl/${CONFIG}.yaml" "${PKG}/src/telecom_boed/learn/tau2_agent_loop.py" "${PKG}/src/telecom_boed/learn/tau2_episode.py" "${PKG}/shims/vllm031/sitecustomize.py"
} 2>&1 | tee "${OUT}/job_info_${SLURM_JOB_ID}.txt"
echo "[grpo] start=$(date -Is)"
# v3: per-GPU memory every 10 s (index, used MiB, total MiB) for OOM diagnosis
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -l 10 > "${OUT}/gpu_mem_${SLURM_JOB_ID}.csv" 2>&1 &
SAMPLER=$!
# v4: host memory used (MiB) every 10 s
( while sleep 10; do echo "$(date +%s),$(free -m | awk '/^Mem:/{print $3}')"; done ) > "${OUT}/host_mem_${SLURM_JOB_ID}.csv" 2>&1 &
HSAMPLER=$!
set +e
"${PY}" -m verl.trainer.main_ppo "${ARGS[@]}"; rc=$?
set -e
kill "${SAMPLER}" "${HSAMPLER}" 2>/dev/null || true
echo "[grpo] end=$(date -Is) rc=${rc}"
exit ${rc}
