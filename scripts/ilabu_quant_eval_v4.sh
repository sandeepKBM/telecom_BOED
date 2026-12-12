#!/bin/bash
# v4 = v3 + ADAPTER (default /tmp/ss5772_q/sftv2l_e2) and LORA_NAME (default sftv2l) knobs, so another LoRA (e.g. a GRPO checkpoint) is served the same way. v3 header follows.
# [telecom_boed] v3 of ilabu_quant_eval_v2.sh: run name = <config name>_ilabu_<stamp>; TAU2_TIMEOUT_S default 14400 (160-episode test-40 arms);
# cleanup also copies simulations/*/results.json to the run-folder top (cp -n) so scripts/guess_eval.py finds it. Everything else as v2:
# [telecom_boed] v2 of ilabu_quant_eval_v1.sh: + NCCL_P2P_DISABLE=1 and vLLM --disable-custom-all-reduce. v1 hung for 30+ min in
# NCCL init with TP=2 on GPUs 2,3 (both at 100% util, 326 MiB): PCIe peer-to-peer between these A4000s does not work, so NCCL goes
# through shared memory and vLLM's P2P custom all-reduce is off. Startup timeout 900 s. Everything else as v1:
# [telecom_boed] S7 quantisation check on ilabu (not Slurm; 8x A4000 16 GB, user slice capped at 43.7 GB, /tmp = tmpfs counted in
# that cap, /var/tmp 10 GB per-user quota, processes die without a login session: keep `tmux ilabukeep` on westeros alive).
# One arm per call: vLLM 0.31 serves Qwen/Qwen3-8B + the SFT v2 LoRA (served name `sftv2l`) with tensor parallel 2 on GPUS, at
# bf16 (ARM=bf16) or FP8 (ARM=fp8: --quantization fp8, online, weight-only on sm_86); agent and customer simulator share the server.
# Then tau2 episodes through telecom_boed.tau2_ext.launch --config CFG (same path as slurm/local_tau2_vllm.sh MODE=launch).
# Serving flags = the Perlmutter s6 eval (max-model-len 32768, gpu util 0.90, prefix caching, seed 0, hermes tool parser) + TP=2.
# Memory guard: the user slice's anon+shmem (memory.stat) is sampled every 5 s (mem.csv); at >= MEM_KILL_GB (38) this script stops the arm
# itself (SIGTERM to this script: exit 143, a MEMKILL line in job_info.txt) before oomd kills the whole slice at 43.7 GB.
# Usage (on ilabu): bash scripts/ilabu_quant_eval_v3.sh ARM CFG     e.g. bf16 configs/runs/s7q_sftv2l_bf16_pool20.yaml
# Knobs: GPUS (2,3), PORT (8731), MEM_KILL_GB (38), HEALTH_TIMEOUT_S (1800), TAU2_TIMEOUT_S (7200).
# Staged inputs: /var/tmp/ss5772/ddl-vllm (env copy; run via python -m, the copied bin/ shebangs point at ilab3's path),
# /tmp/ss5772_q/sftv2l_e2 (adapter; /var/tmp quota is full), /tmp/ss5772_q/hf/hub/models--Qwen--Qwen3-8B (weights; not NFS: no mmap of weights from NFS).
# Output: results/runs/s7q_<ARM>_ilabu_<stamp>/ (job_info.txt, mem.csv, results.json, run_meta.json, log tails, events.jsonl).
set -euo pipefail
ARM="${1:?ARM bf16|fp8}"; CFG="${2:?CFG run config}"
[[ "${ARM}" == bf16 || "${ARM}" == fp8 ]] || { echo "ARM must be bf16 or fp8" >&2; exit 2; }
HERE=/common/users/ss5772/ddl/telecom_boed; REPO="$(dirname "${HERE}")"; cd "${HERE}"
[[ -f "${CFG}" ]] || { echo "missing ${CFG}" >&2; exit 2; }
VT=/var/tmp/ss5772; S=/tmp/ss5772_q; ENV="${VT}/ddl-vllm"; ADAPTER="${ADAPTER:-${S}/sftv2l_e2}"; LORA_NAME="${LORA_NAME:-sftv2l}"; HF="${S}/hf"
ENVS=/common/users/ss5772/conda_envs; TAU2=/common/users/ss5772/external/tau2-bench; TAU2_SHA=4ce7c0397c1eb65c9bbe59aeacfe1ca44a1cd699
GPUS="${GPUS:-2,3}"; PORT="${PORT:-8731}"; MEM_KILL_GB="${MEM_KILL_GB:-38}"
STAMP="$(date +%Y%m%d_%H%M%S)"; NAME="$(basename "${CFG}" .yaml)_ilabu_${STAMP}"; RUN="${S}/run_${NAME}"; OUT="${HERE}/results/runs/${NAME}"
mkdir -p "${RUN}/home" "${RUN}/cache" "${OUT}"
EVENTS="${OUT}/events.jsonl"
ev() { python3 -I "${HERE}/scripts/run_events.py" emit --out "${EVENTS}" --run "${NAME}" "$@" 2>/dev/null || true; }

[[ -x "${ENV}/bin/python" ]] || { echo "missing ${ENV}" >&2; exit 2; }
[[ -f "${ADAPTER}/adapter_config.json" ]] || { echo "missing ${ADAPTER}" >&2; exit 2; }
[[ -d "${HF}/hub/models--Qwen--Qwen3-8B" ]] || { echo "missing weights under ${HF}" >&2; exit 2; }
[[ "$(git -C "${TAU2}" rev-parse HEAD)" == "${TAU2_SHA}" ]] || { echo "tau2 clone not at ${TAU2_SHA}" >&2; exit 2; }
for g in ${GPUS//,/ }; do
  used=$(nvidia-smi -i "${g}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  [[ "${used}" -le 1500 ]] || { echo "GPU ${g} holds ${used} MiB - not idle; refusing" >&2; exit 4; }
done

export CUDA_VISIBLE_DEVICES="${GPUS}" HF_HOME="${HF}" HF_HUB_CACHE="${HF}/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE
export HOME="${RUN}/home" VLLM_CONFIG_ROOT="${RUN}/home/.config/vllm" VLLM_DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export TMPDIR="${S}/t$$" VLLM_CACHE_ROOT="${RUN}/cache/vllm" XDG_CACHE_HOME="${RUN}/cache/xdg"
export TRITON_CACHE_DIR="${RUN}/cache/triton" TORCHINDUCTOR_CACHE_DIR="${RUN}/cache/inductor"
export NCCL_P2P_DISABLE=1 NCCL_DEBUG=INFO
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "${TMPDIR}"
Q=(); [[ "${ARM}" == fp8 ]] && Q=(--quantization fp8)

# non-reclaimable slice memory = anon (process memory) + shmem (tmpfs files: weights, adapter, run dir); memory.current also counts
# page cache, which the kernel reclaims before the cap, so it would trip the guard early
SLICE_STAT="/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.stat"
mem_gb() { awk '$1=="anon"||$1=="shmem"{s+=$2} END{printf "%.2f", s/1e9}' "${SLICE_STAT}"; }

VPID=; TPID=; GPID=
cleanup() {
  rc=$?; set +e; trap - EXIT
  [[ -n "${GPID}" ]] && kill "${GPID}" 2>/dev/null
  [[ -n "${TPID}" ]] && kill -TERM -- "-${TPID}" 2>/dev/null
  if [[ -n "${VPID}" ]]; then
    kill -TERM -- "-${VPID}" 2>/dev/null; for _ in $(seq 1 30); do kill -0 "${VPID}" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-${VPID}" 2>/dev/null
  fi
  echo "exit_rc=${rc} wall_s=${SECONDS} mem_peak_gb=$(sort -t, -k2 -g "${OUT}/mem.csv" 2>/dev/null | tail -1 | cut -d, -f2)" >> "${OUT}/job_info.txt"
  cp "${RUN}/results.json" "${RUN}/run_meta.json" "${RUN}/sidecar.jsonl" "${OUT}/" 2>/dev/null
  cp -r "${RUN}/tau2_data/simulations" "${OUT}/simulations" 2>/dev/null
  for f in "${OUT}"/simulations/*/results.json; do [[ -f "${f}" ]] && cp -n "${f}" "${OUT}/results.json"; done 2>/dev/null
  tail -n 200 "${RUN}/tau2.log" > "${OUT}/tau2.log.tail" 2>/dev/null
  head -n 400 "${RUN}/vllm.log" > "${OUT}/vllm.log.head" 2>/dev/null; tail -n 200 "${RUN}/vllm.log" > "${OUT}/vllm.log.tail" 2>/dev/null
  ev --phase step_end exit_rc="${rc}" wall_s="${SECONDS}"
  rm -r -f "${RUN}" "${TMPDIR}"   # own run dir + caches in tmpfs; staged env/weights/adapter are kept
  exit "${rc}"
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

{ echo "run=${NAME} host=$(hostname) date=$(date -Is) arm=${ARM} cfg=${CFG} gpus=${GPUS} mem_kill_gb=${MEM_KILL_GB}"
  nvidia-smi -i "${GPUS}" --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  "${ENV}/bin/python" -I -c "import importlib.metadata as m,torch;print('vllm',m.version('vllm'),'torch',torch.__version__,'cuda',torch.version.cuda)"
  echo "tau2_sha=$(git -C "${TAU2}" rev-parse HEAD) adapter_md5=$(md5sum "${ADAPTER}/adapter_model.safetensors" | cut -c1-12)"
  echo "serving: nccl_p2p=off custom_allreduce=off tp=2 max_model_len=32768 gpu_util=0.90 prefix_cache=on seed=0 quant='${Q[*]:-none}' lora=${LORA_NAME} rank<=64"
} 2>&1 | tee "${OUT}/job_info.txt"
ev --phase step_start host="$(hostname)" arm="${ARM}" gpus="${GPUS}"

# memory guard (5 s): stop this arm before the slice cap
( echo "t_s,slice_gb" > "${OUT}/mem.csv"; t0=${SECONDS}
  while :; do m=$(mem_gb); echo "$((SECONDS - t0)),${m}" >> "${OUT}/mem.csv"
    if awk -v m="${m}" -v k="${MEM_KILL_GB}" 'BEGIN{exit !(m >= k)}'; then echo "MEMKILL slice=${m} GB >= ${MEM_KILL_GB}" >> "${OUT}/job_info.txt"; kill -TERM $$; exit 0; fi
    sleep 5; done ) &
GPID=$!

t0=${SECONDS}
setsid "${ENV}/bin/python" -m vllm.entrypoints.cli.main serve Qwen/Qwen3-8B --host 127.0.0.1 --port "${PORT}" --served-model-name Qwen/Qwen3-8B \
  --tensor-parallel-size 2 --disable-custom-all-reduce --max-model-len 32768 --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice --tool-call-parser hermes --enable-prefix-caching --seed 0 \
  --enable-lora --max-lora-rank 64 --lora-modules "${LORA_NAME}=${ADAPTER}" "${Q[@]}" > "${RUN}/vllm.log" 2>&1 &
VPID=$!
for _ in $(seq 1 $(( ${HEALTH_TIMEOUT_S:-900} / 5 ))); do
  curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null && break
  kill -0 "${VPID}" 2>/dev/null || { echo "vLLM died during startup" >&2; tail -n 40 "${RUN}/vllm.log" >&2; exit 1; }
  sleep 5
done
curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null || { echo "vLLM not healthy" >&2; tail -n 40 "${RUN}/vllm.log" >&2; exit 1; }
echo "vllm_ready_s=$((SECONDS - t0)) slice_gb=$(mem_gb)" | tee -a "${OUT}/job_info.txt"
nvidia-smi -i "${GPUS}" --query-gpu=index,memory.used --format=csv,noheader | sed 's/^/gpu_mem_after_load=/' | tee -a "${OUT}/job_info.txt"
grep -m3 -E "GPU KV cache size|Maximum concurrency|Loading weights took|Model loading took" "${RUN}/vllm.log" | sed 's/^/vllm: /' >> "${OUT}/job_info.txt" || true
ev --phase vllm_ready ready_s=$((SECONDS - t0))

cp -r "${TAU2}/data" "${RUN}/tau2_data"
export TAU2_DATA_DIR="${RUN}/tau2_data" PYTHONPATH="${REPO}" VLLM_API_BASE="http://127.0.0.1:${PORT}/v1" TAU2_SAVE_TO="${NAME}" TELECOM_RUN_DIR="${RUN}"
t1=${SECONDS}; set +e
setsid timeout -k 30 "${TAU2_TIMEOUT_S:-14400}" "${ENVS}/ddl-telecom/bin/python" -m telecom_boed.tau2_ext.launch --config "${CFG}" > "${RUN}/tau2.log" 2>&1 &
TPID=$!; wait "${TPID}"; rc=$?; TPID=
set -e
echo "tau2_rc=${rc} tau2_wall_s=$((SECONDS - t1)) slice_gb_end=$(mem_gb)" | tee -a "${OUT}/job_info.txt"
exit "${rc}"
