#!/bin/bash
# [telecom_boed] tp_bench_node_v1: run scripts/rlab_tp_bench_v1.sh on any ilab/rlab node with 2 GPUs >= 24 GB, not only rlab1.
# Stages onto node-local disk first (idempotent, nothing on NFS):
#   * the env pack + Qwen/Qwen3-8B weights via scripts/grpo_local_stage_v1.sh (MODEL=Qwen/Qwen3-8B; it also writes a small fresh LoRA, unused here);
#   * the SFT v2 adapter from Perlmutter sft/sft_v2_label_e2_d0 to /freespace/local/ss5772/grpo_local/sftv2l_e2, checked against the md5 prefix
#     b7f72d5f8098 that the earlier sftv2l evals recorded.
# Then runs the bench unchanged (both arms on this node's 2 GPUs). Usage:
#   cdx-agent --run --detach --host-class slurm-job --gpus 2 --gpu-mem 24 --mem 96G --disk 40G --time 03:30:00 --name s7tp -- bash scripts/tp_bench_node_v1.sh
set -euo pipefail
L=/freespace/local/ss5772/grpo_local
SRC="${ADAPTER_REMOTE:-perlmutter.nersc.gov:/pscratch/sd/k/kbmkbm/ddl/telecom_boed/sft/sft_v2_label_e2_d0}"
WANT=b7f72d5f8098
eval "$(MODEL=Qwen/Qwen3-8B bash /common/users/ss5772/ddl/telecom_boed/scripts/grpo_local_stage_v1.sh)"
A="${L}/sftv2l_e2"
if [[ ! -f "${A}/.ok" ]]; then
  mkdir -p "${A}"
  scp -q -o BatchMode=yes "${SRC}/adapter_config.json" "${SRC}/adapter_model.safetensors" "${A}/"
  got=$(md5sum "${A}/adapter_model.safetensors" | cut -c1-12)
  [[ "${got}" == "${WANT}" ]] || { echo "[tp_bench_node] adapter md5 ${got} != ${WANT}" >&2; exit 3; }
  touch "${A}/.ok"
fi
echo "[tp_bench_node] node=$(hostname) root=${ROOT} hf=${HF_HOME} adapter=${A} gpus=${CUDA_VISIBLE_DEVICES:-unset}" >&2
VENV="${ROOT}/envs/ddl-verl" ADAPTER="${A}" HF="${HF_HOME}" exec bash /common/users/ss5772/ddl/telecom_boed/scripts/rlab_tp_bench_v1.sh
