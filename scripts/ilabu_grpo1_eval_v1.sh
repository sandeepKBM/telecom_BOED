#!/bin/bash
# [telecom_boed] ilabu_grpo1_eval_v1: evaluate the 1-step GRPO checkpoint (s5_fullstep1 global_step_1, PM job 62384529) on ilabu,
# one arm at a time (user slice cap 43.7 GB; one arm peaked at 31.3 GB), same script/flags/GPUs as the SFT v2 test-40 run (v4 = v3 + knobs):
#   1. SFT v2 on dev20 x2 (configs/runs/s6_sftv2l_guess_dev20.yaml): matched baseline on ilabu (the 0.325 SFT v2 dev20 number is from Perlmutter).
#   2. GRPO 1-step on dev20 x2 (s6_grpo1s1_guess_dev20.yaml).   3. GRPO 1-step on test-40 x4 (t40_grpo1s1_guess.yaml).
# Before arm 2 it waits (up to 3 h) for the adapter that scripts/grpo_ckpt_extract_v1.sh writes on rlab1, copies it to /tmp/ss5772_q/grpo1s1
# and checks the md5 against rlab1. User ruling 2026-12-02 "Both". Run inside tmux on ilabu (processes die without a login session).
set -uo pipefail
HERE=/common/users/ss5772/ddl/telecom_boed; cd "${HERE}"
export GPUS="${GPUS:-4,5}"
SRC=rlab1:/freespace/local/ss5772/grpo_eval/grpo1s1/adapter; A=/tmp/ss5772_q/grpo1s1
echo "[grpo1eval] start $(date -Is) gpus=${GPUS}"
bash scripts/ilabu_quant_eval_v4.sh bf16 configs/runs/s6_sftv2l_guess_dev20.yaml; echo "[grpo1eval] arm1 sftv2l dev20 rc=$?"
for i in $(seq 1 180); do
  ssh -o BatchMode=yes -o LogLevel=ERROR rlab1 "test -f /freespace/local/ss5772/grpo_eval/grpo1s1/adapter/adapter_config.json" && break; sleep 60
done
mkdir -p "${A}"
scp -q -o BatchMode=yes "${SRC}/adapter_model.safetensors" "${SRC}/adapter_config.json" "${A}/" || { echo "[grpo1eval] adapter copy failed" >&2; exit 3; }
m1=$(md5sum "${A}/adapter_model.safetensors" | cut -c1-32)
m2=$(ssh -o BatchMode=yes -o LogLevel=ERROR rlab1 "md5sum /freespace/local/ss5772/grpo_eval/grpo1s1/adapter/adapter_model.safetensors" | cut -c1-32)
[[ "${m1}" == "${m2}" ]] || { echo "[grpo1eval] md5 mismatch ${m1} vs ${m2}" >&2; exit 3; }
echo "[grpo1eval] adapter ${A} md5=${m1}"
ADAPTER="${A}" LORA_NAME=grpo1s1 bash scripts/ilabu_quant_eval_v4.sh bf16 configs/runs/s6_grpo1s1_guess_dev20.yaml; echo "[grpo1eval] arm2 grpo1s1 dev20 rc=$?"
ADAPTER="${A}" LORA_NAME=grpo1s1 bash scripts/ilabu_quant_eval_v4.sh bf16 configs/runs/t40_grpo1s1_guess.yaml; echo "[grpo1eval] arm3 grpo1s1 t40 rc=$?"
echo "[grpo1eval] end $(date -Is)"
