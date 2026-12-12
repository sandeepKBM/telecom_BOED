#!/bin/bash
# [telecom_boed] S0 C7: LoRA SFT of Qwen3-8B (guess + action episodes) on Perlmutter: 1 node x 4 A100-40GB, torchrun DDP, 4 ranks.
# Trainer: src/telecom_boed/learn/sft_train.py (global batch 16 seqs = 4 ranks x accum 4, lr 1e-4, LoRA r64/a128, 2 epochs, bf16, grad ckpt).
# Knobs (--export): DATA (REQUIRED: SFT rows jsonl from learn/build_sft.py), TAG (REQUIRED: output name), MAX_STEPS (default unset = full run; smoke: 20),
#   EPOCHS (2), MODEL (Qwen/Qwen3-8B, resolved offline from $SCRATCH/ddl/hf_cache).
# Outputs: $SCRATCH/ddl/telecom_boed/sft/<TAG>/{epoch1,epoch2,...,log.jsonl,train_args.json}; stdout/err in telecom_boed/logs/.
# Smoke:   sbatch -q debug -t 00:30:00 --export=ALL,DATA=...,TAG=smoke,MAX_STEPS=20 telecom_boed/slurm/sft_pm.sbatch
# Full:    sbatch -t 04:00:00 --export=ALL,DATA=...,TAG=sft_v1 telecom_boed/slurm/sft_pm.sbatch      (set -t from the smoke's step time)
# DRY_RUN=1 bash this-file prints the plan and exits (no job, no GPU).
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -t 04:00:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH -J sftpm
#SBATCH -o telecom_boed/logs/%x-%j.out
#SBATCH -e telecom_boed/logs/%x-%j.err
set -euo pipefail
: "${DATA:?set DATA=<sft rows jsonl> via --export}"
: "${TAG:?set TAG=<output name> via --export}"
CFS=/global/cfs/cdirs/m4431/kbmkbm
PY=${CFS}/envs/ddl-verl/bin/python
TORCHRUN=${CFS}/envs/ddl-verl/bin/torchrun
PKG=${CFS}/ddl/telecom_boed
MODEL="${MODEL:-Qwen/Qwen3-8B}"
EPOCHS="${EPOCHS:-2}"
OUT_ROOT="${SCRATCH:-/pscratch/sd/k/kbmkbm}/ddl/telecom_boed/sft"
ARGS=(--data "${DATA}" --tag "${TAG}" --model "${MODEL}" --epochs "${EPOCHS}" --out_root "${OUT_ROOT}")
[[ -n "${MAX_STEPS:-}" ]] && ARGS+=(--max_steps "${MAX_STEPS}")
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "DRY_RUN sft_pm: ${TORCHRUN} --standalone --nproc_per_node=4 -m telecom_boed.learn.sft_train ${ARGS[*]}"
  exit 0
fi
export HF_HOME="${SCRATCH}/ddl/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
NODE_CACHE="/tmp/kbmkbm_sft_${SLURM_JOB_ID}"; mkdir -p "${NODE_CACHE}/home" "${NODE_CACHE}/tmp"
export HOME="${NODE_CACHE}/home" TMPDIR="${NODE_CACHE}/tmp" XDG_CACHE_HOME="${NODE_CACHE}/xdg" TRITON_CACHE_DIR="${NODE_CACHE}/triton" \
       TORCHINDUCTOR_CACHE_DIR="${NODE_CACHE}/inductor"
trap 'rm -rf "${NODE_CACHE}"' EXIT
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 DO_NOT_TRACK=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN PYTHONPATH="${PKG}/src${PYTHONPATH:+:${PYTHONPATH}}"
export MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)" MASTER_PORT=29500
mkdir -p "${OUT_ROOT}/${TAG}"
{ # provenance
  echo "job=${SLURM_JOB_ID} node=$(hostname) tag=${TAG} data=${DATA} model=${MODEL} epochs=${EPOCHS} max_steps=${MAX_STEPS:-}"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  "${PY}" -c "import torch,transformers,peft;print('torch',torch.__version__,'cuda',torch.version.cuda,'nccl',torch.cuda.nccl.version(),'transformers',transformers.__version__,'peft',peft.__version__)"
  md5sum "${DATA}" "${PKG}/src/telecom_boed/learn/sft_train.py" "${PKG}/src/telecom_boed/learn/render.py"
} 2>&1 | tee "${OUT_ROOT}/${TAG}/job_info_${SLURM_JOB_ID}.txt"
echo "[sft] start=$(date -Is)"
set +e
"${TORCHRUN}" --standalone --nproc_per_node=4 -m telecom_boed.learn.sft_train "${ARGS[@]}"; rc=$?
set -e
echo "[sft] end=$(date -Is) rc=${rc}"
exit ${rc}
