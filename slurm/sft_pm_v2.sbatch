#!/bin/bash
# [telecom_boed] LoRA SFT of Qwen3-8B on Perlmutter (v2 of sft_pm.sbatch): 1 node x 4 A100-40GB, torchrun DDP, 4 ranks. Same recipe as v1.
# v2 adds: PACK (env pack unpacked to node-local /tmp, so imports do not read the CFS env), PRETOK (learn/pretok.py build of DATA, skips
#   rendering), version provenance from package metadata (no second full import), code snapshot to the node, GPU memory/util sampler.
# Trainer: src/telecom_boed/learn/sft_train.py (global batch 16 seqs = 4 ranks x accum 4, lr 1e-4, LoRA r64/a128, 2 epochs, bf16, grad ckpt).
# Knobs (--export): DATA (REQUIRED), TAG (REQUIRED), PRETOK (prefix of the pretok build; unset = render on the node), PACK (tar.zst from
#   $SCRATCH/ddl/packs; unset = run from the CFS env), MAX_STEPS (unset = full run; smoke: 20), EPOCHS (2), MODEL (Qwen/Qwen3-8B).
# Outputs: $SCRATCH/ddl/telecom_boed/sft/<TAG>/{epoch1,epoch2,...,log.jsonl,train_args.json,gpu_<job>.csv}; stdout/err in telecom_boed/logs/.
# Smoke:   sbatch -q debug -t 00:30:00 --export=ALL,DATA=...,PRETOK=...,PACK=...,TAG=smoke,MAX_STEPS=20 telecom_boed/slurm/sft_pm_v2.sbatch
# DRY_RUN=1 bash this-file prints the plan and exits (no job, no GPU).
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -t 04:00:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH -J sftpm2
#SBATCH -o telecom_boed/logs/%x-%j.out
#SBATCH -e telecom_boed/logs/%x-%j.err
set -euo pipefail
: "${DATA:?set DATA=<sft rows jsonl> via --export}"
: "${TAG:?set TAG=<output name> via --export}"
CFS=/global/cfs/cdirs/m4431/kbmkbm
PKG=${CFS}/ddl/telecom_boed
MODEL="${MODEL:-Qwen/Qwen3-8B}"
EPOCHS="${EPOCHS:-2}"
OUT_ROOT="${SCRATCH:-/pscratch/sd/k/kbmkbm}/ddl/telecom_boed/sft"
OUT="${OUT_ROOT}/${TAG}"
ARGS=(--data "${DATA}" --tag "${TAG}" --model "${MODEL}" --epochs "${EPOCHS}" --out_root "${OUT_ROOT}")
[[ -n "${MAX_STEPS:-}" ]] && ARGS+=(--max_steps "${MAX_STEPS}")
[[ -n "${PRETOK:-}" ]] && ARGS+=(--pretok "${PRETOK}")
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "DRY_RUN sft_pm_v2: pack=${PACK:-none} python -m torch.distributed.run --standalone --nproc_per_node=4 -m telecom_boed.learn.sft_train ${ARGS[*]}"
  exit 0
fi
export HF_HOME="${SCRATCH}/ddl/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
NODE_CACHE="/tmp/kbmkbm_sft_${SLURM_JOB_ID}"; mkdir -p "${NODE_CACHE}/home" "${NODE_CACHE}/tmp"
export HOME="${NODE_CACHE}/home" TMPDIR="${NODE_CACHE}/tmp" XDG_CACHE_HOME="${NODE_CACHE}/xdg" TRITON_CACHE_DIR="${NODE_CACHE}/triton" \
       TORCHINDUCTOR_CACHE_DIR="${NODE_CACHE}/inductor"
trap 'rm -rf "${NODE_CACHE}"' EXIT
mkdir -p "${OUT}"
echo "[sft] job_start=$(date -Is)"
ROOT="${CFS}"
if [[ -n "${PACK:-}" ]]; then  # v2: env pack -> node-local /tmp
  ROOT="${NODE_CACHE}/root"; mkdir -p "${ROOT}"; t0=$(date +%s)
  zstd -dc "${PACK}" | tar -C "${ROOT}" -xf -
  echo "[sft] pack=$(basename "${PACK}") unpacked in $(( $(date +%s) - t0 )) s; tmp: $(df -h /tmp | tail -1 | tr -s ' ')"
fi
PY=${ROOT}/envs/ddl-verl/bin/python
cp -r "${PKG}/src" "${NODE_CACHE}/pkgsrc"  # v2: code snapshot (edits on CFS do not reach a running job)
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 DO_NOT_TRACK=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN PYTHONPATH="${NODE_CACHE}/pkgsrc${PYTHONPATH:+:${PYTHONPATH}}"
export MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)" MASTER_PORT=29500
{ # provenance (v2: versions from package metadata, no heavy import)
  echo "job=${SLURM_JOB_ID} node=$(hostname) tag=${TAG} data=${DATA} pretok=${PRETOK:-} pack=${PACK:-} model=${MODEL} epochs=${EPOCHS} max_steps=${MAX_STEPS:-}"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  "${PY}" -c "import importlib.metadata as m, sys; print(sys.executable, *[f'{p} {m.version(p)}' for p in ('torch','transformers','peft','numpy')])"
  md5sum "${DATA}" "${PKG}/src/telecom_boed/learn/sft_train.py" "${PKG}/src/telecom_boed/learn/render.py" "${PKG}/src/telecom_boed/learn/pretok.py" \
         ${PRETOK:+"${PRETOK}.npz"}
  if [[ -n "${PACK:-}" ]]; then cat "${PACK}.sha256"; fi
} 2>&1 | tee "${OUT}/job_info_${SLURM_JOB_ID}.txt"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv,noheader -l 10 > "${OUT}/gpu_${SLURM_JOB_ID}.csv" 2>&1 &
SAMPLER=$!
echo "[sft] start=$(date -Is)"
set +e
"${PY}" -m torch.distributed.run --standalone --nproc_per_node=4 -m telecom_boed.learn.sft_train "${ARGS[@]}"; rc=$?
set -e
kill "${SAMPLER}" 2>/dev/null || true
echo "[sft] end=$(date -Is) rc=${rc}"
exit ${rc}
