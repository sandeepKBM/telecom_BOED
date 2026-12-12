#!/bin/bash
# [telecom_boed] rlab_gate2n1_eval_v1: evaluate the 2-node gate GRPO checkpoint (s5_full2n_s1 global_step_1, PM job 62465126, 1 step 20 x 8) on
# 2x A4000 16 GB (rlab3; same GPU model as ilabu, which is fully used by another user). One Slurm job, arms in order:
#   1. gate2n1 dev20 x2 (s6_gate2n1_guess_dev20.yaml)   2. gate2n1 test-40 x4 (t40_gate2n1_guess.yaml)
#   3. SFT v2 dev20 x2 (s6_sftv2l_guess_dev20.yaml): same-node baseline (env check against the ilabu SFT v2 numbers).
# Staging on this node's /freespace/local: env pack from rlab1 (grpo_local_stage_v2.sh), Qwen3-8B weights (stage_weights_local.sh), the SFT v2
# adapter from rlab1, and the gate adapter that scripts/grpo_ckpt_extract_v1.sh (NAME=gate2n1) writes on rlab1 (waits up to 3 h; md5 checked).
# Usage: ssh rlab1 "cd .../telecom_boed && CDX_RAW_SLURM=1 sbatch -w rlab3 --mincpus=8 --mem=96G --gres=gpu:2 -t 06:00:00 -J gate2n1ev \
#   -o logs/gate2n1eval-%j.out --wrap 'bash scripts/rlab_gate2n1_eval_v1.sh'"
set -uo pipefail
HERE=/common/users/ss5772/ddl/telecom_boed; cd "${HERE}"
L=/freespace/local/ss5772; R1=rlab1:${L}
export PACK_REMOTE="${R1}/grpo_local/packs/ddl-verl-env-20261128.tar.zst"
echo "[gate2n1eval] start $(date -Is) host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-}"
timeout -k 30 2400 bash scripts/grpo_local_stage_v2.sh > /dev/null || { echo "[gate2n1eval] env staging failed" >&2; exit 4; }
HFH=$(timeout -k 30 3600 bash scripts/stage_weights_local.sh) || { echo "[gate2n1eval] weight staging failed" >&2; exit 4; }
echo "[gate2n1eval] staged env and weights (HF ${HFH})"
get_adapter() {  # $1 remote dir on rlab1, $2 local dir
  mkdir -p "$2"; scp -q -o BatchMode=yes "rlab1:$1/adapter_model.safetensors" "rlab1:$1/adapter_config.json" "$2/" || return 1
  local m1 m2; m1=$(md5sum "$2/adapter_model.safetensors" | cut -c1-32)
  m2=$(ssh -o BatchMode=yes -o LogLevel=ERROR rlab1 "md5sum $1/adapter_model.safetensors" | cut -c1-32)
  [[ "${m1}" == "${m2}" ]] || { echo "[gate2n1eval] md5 mismatch $1: ${m1} vs ${m2}" >&2; return 1; }
  echo "[gate2n1eval] adapter $2 md5=${m1}"
}
[[ -f "${L}/grpo_local/sftv2l_e2/adapter_config.json" ]] || get_adapter "${L}/grpo_local/sftv2l_e2" "${L}/grpo_local/sftv2l_e2" || exit 3
G=${L}/grpo_eval/gate2n1/adapter
for i in $(seq 1 180); do ssh -o BatchMode=yes -o LogLevel=ERROR rlab1 "test -f ${G}/adapter_config.json" && break; sleep 60; done
get_adapter "${G}" "${G}" || exit 3
ADAPTER="${G}" LORA_NAME=gate2n1 HF="${HFH}" bash scripts/rlab_lora_eval_v3.sh configs/runs/s6_gate2n1_guess_dev20.yaml; echo "[gate2n1eval] arm1 gate2n1 dev20 rc=$?"
ADAPTER="${G}" LORA_NAME=gate2n1 HF="${HFH}" bash scripts/rlab_lora_eval_v3.sh configs/runs/t40_gate2n1_guess.yaml; echo "[gate2n1eval] arm2 gate2n1 t40 rc=$?"
HF="${HFH}" bash scripts/rlab_lora_eval_v3.sh configs/runs/s6_sftv2l_guess_dev20.yaml; echo "[gate2n1eval] arm3 sftv2l dev20 rc=$?"
echo "[gate2n1eval] end $(date -Is)"
