#!/bin/bash
# [telecom_boed] Extract the LoRA adapter from a verl FSDP actor checkpoint (GRPO ckpt/global_step_K/actor) and keep ONLY the adapter on CFS.
# verl's model merger (python -m verl.model_merger merge --backend fsdp) writes <target>/lora_adapter (adapter_model.safetensors +
# adapter_config.json) and also a full merged 16 GB model; the target is node-local /tmp, so the full model is discarded with the job.
# Kept: ${DEST}/ = lora_adapter files + MANIFEST.sha256 + README.txt (source checkpoint, job, date). Refuses to overwrite DEST.
# Usage (from the CFS ddl dir): sbatch --export=ALL,CKPT=<.../ckpt/global_step_K/actor>,DEST=<CFS dir> telecom_boed/slurm/lora_extract_pm_v1.sbatch
# DRY_RUN=1 bash this-file prints the command and exits.
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -t 00:20:00
#SBATCH -N 1
#SBATCH --gpus=1
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -J loraext
#SBATCH -o telecom_boed/logs/%x-%j.out
#SBATCH -e telecom_boed/logs/%x-%j.err
set -euo pipefail
: "${CKPT:?set CKPT=<ckpt/global_step_K/actor>}"; : "${DEST:?set DEST=<CFS output dir>}"
CFS=/global/cfs/cdirs/m4431/kbmkbm
PY=${CFS}/envs/ddl-verl/bin/python
[[ -f "${CKPT}/lora_train_meta.json" && -d "${CKPT}/huggingface" ]] || { echo "not a verl LoRA actor checkpoint: ${CKPT}" >&2; exit 2; }
[[ -e "${DEST}" ]] && { echo "DEST exists, refusing to overwrite: ${DEST}" >&2; exit 2; }
T="/tmp/kbmkbm_loraext_${SLURM_JOB_ID:-dry}"
CMD=("${PY}" -m verl.model_merger merge --backend fsdp --local_dir "${CKPT}" --target_dir "${T}")
if [[ "${DRY_RUN:-0}" == "1" ]]; then echo "DRY_RUN: PYTHONPATH=${CFS}/src/verl-ddl ${CMD[*]} ; cp ${T}/lora_adapter/* -> ${DEST}"; exit 0; fi
trap 'rm -rf "${T}"' EXIT
export PYTHONPATH="${CFS}/src/verl-ddl" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=16 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "${T}"
"${CMD[@]}"
[[ -f "${T}/lora_adapter/adapter_model.safetensors" ]] || { echo "merger wrote no lora_adapter/adapter_model.safetensors" >&2; ls -la "${T}" >&2; exit 1; }
mkdir -p "${DEST}"
cp "${T}/lora_adapter/"* "${DEST}/"
( cd "${DEST}" && sha256sum adapter_model.safetensors adapter_config.json > MANIFEST.sha256 )
{ echo "LoRA adapter extracted from ${CKPT}"
  echo "job=${SLURM_JOB_ID} date=$(date -Is) tool=verl.model_merger (fsdp backend; full merged model discarded)"
  echo "ckpt lora_train_meta.json: $(cat "${CKPT}/lora_train_meta.json")"
} > "${DEST}/README.txt"
ls -la "${DEST}"
