#!/bin/bash
# v3 = v2 + LORA_NAME knob (served LoRA name, default sftv2l) so another adapter (e.g. a GRPO checkpoint) is served under the name its run config uses. v2 header follows.
# [telecom_boed] v2 of rlab_sftv2l_eval_v1.sh: TMPDIR = short node-local path /freespace/local/ss5772/t<pid> (v1 failed: vLLM's zmq ipc socket
# path under the run dir exceeded the 107-char sun_path limit); idle check only on the step's own GPUs. Everything else as v1:
# [telecom_boed] rlab twin of scripts/ilabu_quant_eval_v3.sh (bf16 arm only): a step inside the ss5772 GPU hold on rlab1 (2x RTX 4500 Ada
# 24 GB, given by the step's CUDA_VISIBLE_DEVICES). vLLM 0.31.0 from the GRPO pack env (ddl-verl) serves Qwen/Qwen3-8B + the SFT v2 LoRA
# (served name `sftv2l`) with tensor parallel 2; agent and customer simulator share the server. Then tau2 episodes through
# telecom_boed.tau2_ext.launch --config CFG. Serving flags = ilabu v3 (max-model-len 32768, gpu util 0.90, prefix caching, seed 0,
# hermes tool parser, NCCL P2P off, custom all-reduce off, TP 2). Differences from ilabu: GPU model (4500 Ada, not A4000), the vLLM
# env (same vLLM version, different install), no user-slice memory guard (the Slurm step has its own memory limit).
# Usage: cdx-agent --run --detach --gpus 2 --mem 96G --time 04:00:00 --name NAME -- bash scripts/rlab_sftv2l_eval_v2.sh CFG
# Knobs: PORT (8741), HEALTH_TIMEOUT_S (1800), TAU2_TIMEOUT_S (14400), VENV (pack python dir), ADAPTER, HF (HF_HOME with hub/).
# Output: results/runs/<cfg name>_rlab_<stamp>/ (job_info.txt, results.json, run_meta.json, sidecar.jsonl, simulations/, log tails, events.jsonl).
set -euo pipefail
CFG="${1:?CFG run config}"; LORA_NAME="${LORA_NAME:-sftv2l}"
HERE=/common/users/ss5772/ddl/telecom_boed; REPO="$(dirname "${HERE}")"; cd "${HERE}"
[[ -f "${CFG}" ]] || { echo "missing ${CFG}" >&2; exit 2; }
L=/freespace/local/ss5772
VENV="${VENV:-${L}/grpo_local/root_ddl-verl-env-20261128/envs/ddl-verl}"; ADAPTER="${ADAPTER:-${L}/grpo_local/sftv2l_e2}"; HF="${HF:-${L}/hf_cache}"
ENVS=/common/users/ss5772/conda_envs; TAU2=/common/users/ss5772/external/tau2-bench; TAU2_SHA=4ce7c0397c1eb65c9bbe59aeacfe1ca44a1cd699
PORT="${PORT:-8741}"; GPUS="${CUDA_VISIBLE_DEVICES:?run as a GPU step (CUDA_VISIBLE_DEVICES unset)}"
STAMP="$(date +%Y%m%d_%H%M%S)"; NAME="$(basename "${CFG}" .yaml)_rlab_${STAMP}"; RUN="${L}/telecom_boed/runs/${NAME}"; OUT="${HERE}/results/runs/${NAME}"
mkdir -p "${RUN}/home" "${RUN}/cache" "${OUT}"; SHORT_TMP="${L}/t$$"; mkdir -p "${SHORT_TMP}"
EVENTS="${OUT}/events.jsonl"
ev() { python3 -I "${HERE}/scripts/run_events.py" emit --out "${EVENTS}" --run "${NAME}" "$@" 2>/dev/null || true; }

[[ -x "${VENV}/bin/python" ]] || { echo "missing ${VENV}" >&2; exit 2; }
[[ -f "${ADAPTER}/adapter_config.json" ]] || { echo "missing ${ADAPTER}" >&2; exit 2; }
[[ -d "${HF}/hub/models--Qwen--Qwen3-8B" ]] || { echo "missing weights under ${HF}" >&2; exit 2; }
[[ "$(git -C "${TAU2}" rev-parse HEAD)" == "${TAU2_SHA}" ]] || { echo "tau2 clone not at ${TAU2_SHA}" >&2; exit 2; }
[[ "$(echo "${GPUS}" | tr ',' '\n' | wc -l)" == 2 ]] || { echo "need exactly 2 GPUs, got ${GPUS}" >&2; exit 2; }
n_apps=$(nvidia-smi -i "${GPUS}" --query-compute-apps=pid --format=csv,noheader | wc -l)
[[ "${n_apps}" == 0 ]] || { echo "a process already runs on the step's GPUs (${n_apps}); refusing" >&2; nvidia-smi >&2; exit 4; }

export HF_HOME="${HF}" HF_HUB_CACHE="${HF}/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE PYTHONPATH
export HOME="${RUN}/home" VLLM_CONFIG_ROOT="${RUN}/home/.config/vllm" VLLM_DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export TMPDIR="${SHORT_TMP}" VLLM_CACHE_ROOT="${RUN}/cache/vllm" XDG_CACHE_HOME="${RUN}/cache/xdg"
export TRITON_CACHE_DIR="${RUN}/cache/triton" TORCHINDUCTOR_CACHE_DIR="${RUN}/cache/inductor"
export NCCL_P2P_DISABLE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1

VPID=; TPID=
cleanup() {
  rc=$?; set +e; trap - EXIT
  [[ -n "${TPID}" ]] && kill -TERM -- "-${TPID}" 2>/dev/null
  if [[ -n "${VPID}" ]]; then
    kill -TERM -- "-${VPID}" 2>/dev/null; for _ in $(seq 1 30); do kill -0 "${VPID}" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-${VPID}" 2>/dev/null
  fi
  echo "exit_rc=${rc} wall_s=${SECONDS}" >> "${OUT}/job_info.txt"
  cp "${RUN}/results.json" "${RUN}/run_meta.json" "${RUN}/sidecar.jsonl" "${OUT}/" 2>/dev/null
  cp -r "${RUN}/tau2_data/simulations" "${OUT}/simulations" 2>/dev/null
  for f in "${OUT}"/simulations/*/results.json; do [[ -f "${f}" ]] && cp -n "${f}" "${OUT}/results.json"; done 2>/dev/null
  tail -n 200 "${RUN}/tau2.log" > "${OUT}/tau2.log.tail" 2>/dev/null
  head -n 400 "${RUN}/vllm.log" > "${OUT}/vllm.log.head" 2>/dev/null; tail -n 200 "${RUN}/vllm.log" > "${OUT}/vllm.log.tail" 2>/dev/null
  ev --phase step_end exit_rc="${rc}" wall_s="${SECONDS}"
  rm -r -f "${RUN}" "${SHORT_TMP}"   # own run dir + caches; staged env/weights/adapter are kept
  exit "${rc}"
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

{ echo "run=${NAME} host=$(hostname) date=$(date -Is) cfg=${CFG} gpus=${GPUS}"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  "${VENV}/bin/python" -I -c "import importlib.metadata as m,torch;print('vllm',m.version('vllm'),'torch',torch.__version__,'cuda',torch.version.cuda)"
  echo "tau2_sha=$(git -C "${TAU2}" rev-parse HEAD) adapter_md5=$(md5sum "${ADAPTER}/adapter_model.safetensors" | cut -c1-12)"
  echo "serving: nccl_p2p=off custom_allreduce=off tp=2 max_model_len=32768 gpu_util=0.90 prefix_cache=on seed=0 quant=none lora=${LORA_NAME} rank<=64"
} 2>&1 | tee "${OUT}/job_info.txt"
ev --phase step_start host="$(hostname)" gpus="${GPUS}"

t0=${SECONDS}
setsid "${VENV}/bin/python" -m vllm.entrypoints.cli.main serve Qwen/Qwen3-8B --host 127.0.0.1 --port "${PORT}" --served-model-name Qwen/Qwen3-8B \
  --tensor-parallel-size 2 --disable-custom-all-reduce --max-model-len 32768 --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice --tool-call-parser hermes --enable-prefix-caching --seed 0 \
  --enable-lora --max-lora-rank 64 --lora-modules "${LORA_NAME}=${ADAPTER}" > "${RUN}/vllm.log" 2>&1 &
VPID=$!
for _ in $(seq 1 $(( ${HEALTH_TIMEOUT_S:-1800} / 5 ))); do
  curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null && break
  kill -0 "${VPID}" 2>/dev/null || { echo "vLLM died during startup" >&2; tail -n 40 "${RUN}/vllm.log" >&2; exit 1; }
  sleep 5
done
curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null || { echo "vLLM not healthy" >&2; tail -n 40 "${RUN}/vllm.log" >&2; exit 1; }
echo "vllm_ready_s=$((SECONDS - t0))" | tee -a "${OUT}/job_info.txt"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed 's/^/gpu_mem_after_load=/' | tee -a "${OUT}/job_info.txt"
grep -m3 -E "GPU KV cache size|Maximum concurrency|Loading weights took|Model loading took" "${RUN}/vllm.log" | sed 's/^/vllm: /' >> "${OUT}/job_info.txt" || true
ev --phase vllm_ready ready_s=$((SECONDS - t0))

cp -r "${TAU2}/data" "${RUN}/tau2_data"
export TAU2_DATA_DIR="${RUN}/tau2_data" PYTHONPATH="${REPO}" VLLM_API_BASE="http://127.0.0.1:${PORT}/v1" TAU2_SAVE_TO="${NAME}" TELECOM_RUN_DIR="${RUN}"
t1=${SECONDS}; set +e
setsid timeout -k 30 "${TAU2_TIMEOUT_S:-14400}" "${ENVS}/ddl-telecom/bin/python" -m telecom_boed.tau2_ext.launch --config "${CFG}" > "${RUN}/tau2.log" 2>&1 &
TPID=$!; wait "${TPID}"; rc=$?; TPID=
set -e
echo "tau2_rc=${rc} tau2_wall_s=$((SECONDS - t1))" | tee -a "${OUT}/job_info.txt"
exit "${rc}"
