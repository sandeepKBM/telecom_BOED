#!/bin/bash
# v2 = v1 with the node-local base dir from LOCAL_BASE (default /freespace/local/ss5772), so nodes with only /tmp work. v1 header follows.
# [telecom_boed] S5 local GRPO smoke, step 1 (called by slurm/grpo_local_smoke_v1.sh on the GPU node; needs no GPU): stage onto the
# node's local disk only (never NFS or /filer): the Perlmutter env pack (same torch/vLLM/verl build, CUDA 13 wheels; driver >= 580),
# the small base model, a fresh LoRA. Idempotent: the pack unpacks into root_<pack>/ and is marked .ok only when complete; a dir
# without .ok is refused (inspect it).
# Knobs: PACK_REMOTE (perlmutter.nersc.gov:/pscratch/sd/k/kbmkbm/ddl/packs/ddl-verl-env-20261128.tar.zst), MODEL (Qwen/Qwen3-1.7B).
# stdout: KEY=VALUE lines (ROOT, HF_HOME, MODEL_DIR, ADAPTER); progress on stderr.
set -euo pipefail
PKG=/common/users/ss5772/ddl/telecom_boed
LOCAL_BASE="${LOCAL_BASE:-/freespace/local/ss5772}"; L="${LOCAL_BASE}/grpo_local"
PACK_REMOTE="${PACK_REMOTE:-perlmutter.nersc.gov:/pscratch/sd/k/kbmkbm/ddl/packs/ddl-verl-env-20261128.tar.zst}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
HF="${LOCAL_BASE}/hf_cache"
mkdir -p "${L}/packs" "${HF}"
echo "[stage] node=$(hostname) $(df -h "${LOCAL_BASE}" | tail -1 | tr -s ' ')" >&2
exec 9> "${L}/.stage.lock"; flock 9
NAME="$(basename "${PACK_REMOTE}" .tar.zst)"
PACK="${L}/packs/${NAME}.tar.zst"
ROOT="${L}/root_${NAME}"
if [[ ! -f "${ROOT}/.ok" ]]; then
  [[ -e "${ROOT}" ]] && { echo "[stage] ${ROOT} exists without .ok (partial unpack): inspect/remove it first" >&2; exit 1; }
  if [[ ! -f "${PACK}.ok" ]]; then
    t0=$(date +%s)
    scp -q -o BatchMode=yes "${PACK_REMOTE}" "${PACK_REMOTE}.sha256" "${L}/packs/"
    (cd "${L}/packs" && sha256sum -c "${NAME}.tar.zst.sha256" >&2) && touch "${PACK}.ok"
    echo "[stage] fetched ${NAME} in $(( $(date +%s) - t0 )) s" >&2
  fi
  mkdir -p "${ROOT}"; t0=$(date +%s)
  zstd -dc "${PACK}" | tar -C "${ROOT}" -xf -
  touch "${ROOT}/.ok"
  echo "[stage] unpacked ${NAME} in $(( $(date +%s) - t0 )) s" >&2
fi
PY="${ROOT}/envs/ddl-verl/bin/python"
# the login profile sets HUGGINGFACE_HUB_CACHE/TRANSFORMERS_CACHE to /filer (full, shared): override all of them
export HF_HOME="${HF}" HF_HUB_CACHE="${HF}/hub" HUGGINGFACE_HUB_CACHE="${HF}/hub" TRANSFORMERS_CACHE="${HF}/hub"
MODEL_DIR=$(PYTHONNOUSERSITE=1 "${PY}" -c "
from huggingface_hub import snapshot_download
print(snapshot_download('${MODEL}', allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja']))")
ADAPTER="${L}/adapter_$(basename "${MODEL}" | tr 'A-Z.' 'a-zp')_r64"
OMP_NUM_THREADS=4 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 "${PY}" "${PKG}/scripts/s5_make_smoke_adapter.py" "${MODEL_DIR}" "${ADAPTER}" >&2
echo "ROOT=${ROOT}"; echo "HF_HOME=${HF}"; echo "MODEL_DIR=${MODEL_DIR}"; echo "ADAPTER=${ADAPTER}"
