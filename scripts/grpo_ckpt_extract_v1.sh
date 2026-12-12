#!/bin/bash
# [telecom_boed] grpo_ckpt_extract_v1: pull the trained LoRA adapter out of a verl FSDP GRPO checkpoint (CPU only).
# 1. scp <PM actor dir> (4 rank shards ~17 GB + extra_state + fsdp_config + lora_train_meta + huggingface/) to node-local disk.
# 2. verl.model_merger (backend fsdp; reads lora_train_meta.json -> r/alpha) writes the merged HF model and a PEFT adapter dir.
# 3. Copy the adapter dir to OUT_ADAPTER, write md5 + tensor count + per-tensor diff vs the SFT v2 init adapter (adapter_diff.txt).
# Knobs: PM_ACTOR (perlmutter.nersc.gov:/pscratch/sd/k/kbmkbm/ddl/telecom_boed/grpo/s5_fullstep1/ckpt/global_step_1/actor),
#   NAME (grpo1s1), INIT_ADAPTER (/freespace/local/ss5772/grpo_local/sftv2l_e2, the SFT v2 adapter the run started from).
# Usage (rlab1, CPU job): sbatch -w rlab1 --mincpus=8 --mem=96G -t 90 -o logs/ckptx-%j.out --wrap "bash scripts/grpo_ckpt_extract_v1.sh"
set -euo pipefail
PKG=/common/users/ss5772/ddl/telecom_boed
PM_ACTOR="${PM_ACTOR:-perlmutter.nersc.gov:/pscratch/sd/k/kbmkbm/ddl/telecom_boed/grpo/s5_fullstep1/ckpt/global_step_1/actor}"
NAME="${NAME:-grpo1s1}"; INIT_ADAPTER="${INIT_ADAPTER:-/freespace/local/ss5772/grpo_local/sftv2l_e2}"
B=/freespace/local/ss5772/grpo_eval/${NAME}; ROOT=$(ls -d /freespace/local/ss5772/grpo_local/root_ddl-verl-env-20261128)
PY="${ROOT}/envs/ddl-verl/bin/python"
export PYTHONPATH="${ROOT}/src/verl-ddl" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TMPDIR="${B}/tmp" HF_HUB_OFFLINE=1
mkdir -p "${B}/tmp" "${B}/merged"
if [[ ! -f "${B}/actor/.ok" ]]; then
  t0=$(date +%s); scp -q -r -o BatchMode=yes "${PM_ACTOR}" "${B}/" && touch "${B}/actor/.ok"
  echo "[ckptx] fetched $(du -sh "${B}/actor" | cut -f1) in $(( $(date +%s) - t0 )) s"
fi
"${PY}" -m verl.model_merger merge --backend fsdp --local_dir "${B}/actor" --target_dir "${B}/merged"
AD=$(dirname "$(find "${B}/merged" -name adapter_model.safetensors | head -1)")
[[ -f "${AD}/adapter_config.json" ]] || { echo "[ckptx] no adapter written under ${B}/merged" >&2; exit 3; }
mkdir -p "${B}/adapter"; cp "${AD}/adapter_model.safetensors" "${AD}/adapter_config.json" "${B}/adapter/"
md5sum "${B}/adapter/adapter_model.safetensors"
"${PY}" - "${B}/adapter" "${INIT_ADAPTER}" <<'EOF' | tee "${B}/adapter_diff.txt"
import json, sys
from safetensors.torch import load_file
new, old = load_file(f"{sys.argv[1]}/adapter_model.safetensors"), load_file(f"{sys.argv[2]}/adapter_model.safetensors")
norm = lambda k: k.replace(".default", "")
o = {norm(k): v for k, v in old.items()}
common = [k for k in new if norm(k) in o]
d = [(new[k].float() - o[norm(k)].float()).abs().max().item() for k in common]
print(f"tensors new={len(new)} init={len(old)} matched={len(common)} dtype={next(iter(new.values())).dtype}")
print(f"max_abs_diff max={max(d):.3e} mean={sum(d)/len(d):.3e} n_changed={sum(x > 0 for x in d)}")
print("cfg", json.dumps({k: json.load(open(f'{sys.argv[1]}/adapter_config.json')).get(k) for k in ('r', 'lora_alpha', 'target_modules', 'base_model_name_or_path')}))
EOF
echo "[ckptx] adapter: ${B}/adapter"
