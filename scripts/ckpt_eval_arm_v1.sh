#!/bin/bash
# [telecom_boed] ckpt_eval_arm_v1: one eval arm for an extracted GRPO adapter, on ilabu or inside an rlab Slurm GPU job.
# Waits (up to 3 h) for the adapter scripts/grpo_ckpt_extract_v1.sh (NAME=...) writes on rlab1, copies it to this host, checks md5 against rlab1,
# then runs the eval with the adapter served as NAME:
#   HOSTKIND=ilabu: scripts/ilabu_quant_eval_v4.sh bf16 (adapter in /tmp/ss5772_q/NAME; GPUS knob, default 4,5; run inside tmux on ilabu)
#   HOSTKIND=rlab:  scripts/rlab_lora_eval_v3.sh (adapter in /freespace/local/ss5772/grpo_eval/NAME/adapter; needs the env + weights staged)
# SET: dev20 -> configs/runs/s6_<NAME>_guess_dev20.yaml, t40 -> configs/runs/t40_<NAME>_guess.yaml.
# Usage: HOSTKIND=ilabu bash scripts/ckpt_eval_arm_v1.sh NAME SET
set -uo pipefail
NAME="${1:?NAME}"; SET="${2:?SET dev20|t40}"; HOSTKIND="${HOSTKIND:?ilabu|rlab}"
HERE=/common/users/ss5772/ddl/telecom_boed; cd "${HERE}"
case "${SET}" in dev20) CFG=configs/runs/s6_${NAME}_guess_dev20.yaml;; t40) CFG=configs/runs/t40_${NAME}_guess.yaml;; *) echo "SET dev20|t40" >&2; exit 2;; esac
[[ -f "${CFG}" ]] || { echo "missing ${CFG}" >&2; exit 2; }
R=/freespace/local/ss5772/grpo_eval/${NAME}/adapter
case "${HOSTKIND}" in ilabu) A=/tmp/ss5772_q/${NAME};; rlab) A=${R};; *) echo "HOSTKIND ilabu|rlab" >&2; exit 2;; esac
echo "[ckpteval] start $(date -Is) host=$(hostname) name=${NAME} set=${SET} cfg=${CFG}"
for i in $(seq 1 180); do ssh -o BatchMode=yes -o LogLevel=ERROR rlab1 "test -f ${R}/adapter_config.json" && break; sleep 60; done
if [[ "$(hostname -s)" != rlab1 ]]; then
  mkdir -p "${A}"
  scp -q -o BatchMode=yes "rlab1:${R}/adapter_model.safetensors" "rlab1:${R}/adapter_config.json" "${A}/" || { echo "[ckpteval] adapter copy failed" >&2; exit 3; }
fi
m1=$(md5sum "${A}/adapter_model.safetensors" | cut -c1-32)
m2=$(ssh -o BatchMode=yes -o LogLevel=ERROR rlab1 "md5sum ${R}/adapter_model.safetensors" | cut -c1-32)
[[ "${m1}" == "${m2}" ]] || { echo "[ckpteval] md5 mismatch ${m1} vs ${m2}" >&2; exit 3; }
echo "[ckpteval] adapter ${A} md5=${m1}"
if [[ "${HOSTKIND}" == ilabu ]]; then
  ADAPTER="${A}" LORA_NAME="${NAME}" bash scripts/ilabu_quant_eval_v4.sh bf16 "${CFG}"; rc=$?
else
  ADAPTER="${A}" LORA_NAME="${NAME}" HF=/freespace/local/ss5772/hf_cache bash scripts/rlab_lora_eval_v3.sh "${CFG}"; rc=$?
fi
echo "[ckpteval] ${NAME} ${SET} rc=${rc} end $(date -Is)"
