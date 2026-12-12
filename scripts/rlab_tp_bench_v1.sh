#!/bin/bash
# [telecom_boed] s7 TP bench v1: is serving Qwen3-8B + SFT v2 LoRA as two TP=1 vLLM servers (one per GPU) faster than one TP=2 server on the same
# 2 GPUs? Timing only. One step inside the ss5772 GPU hold on rlab1 (2x RTX 4500 Ada 24 GB). Arm tp2, then arm tp1x2, sequentially, same request
# file, same max-model-len / gpu-memory-utilization / flags (serving flags = rlab_sftv2l_eval_v2.sh). Each arm starts with a fresh cache dir
# (cold compile) and the prefix cache is reset before every measured run (needs VLLM_SERVER_DEV_MODE=1), so all runs start from the same state.
# Usage: cdx-agent --run --detach --gpus 2 --mem 96G --time 03:00:00 --name s7tp -- bash scripts/rlab_tp_bench_v1.sh
# Knobs: REQS (results/runs/s7tp_inputs/requests.jsonl), CONCS ("3 8 16"), EPISODES (30; 0 = all 108), MAX_LEN (20480), GPU_UTIL (0.90), ARMS ("tp2 tp1x2"),
#        PORT (8741), HEALTH_TIMEOUT_S (1800), VENV, ADAPTER, HF.
# MAX_LEN: longest replayed request = 19248 tokens (prompt+completion), so 20480 is the smallest 4096-multiple that serves every request. If TP=1 cannot
#   hold that many KV tokens vLLM refuses to start; the script then records "TP1_CANNOT_SERVE" in bench.md and exits 5 (it does NOT lower MAX_LEN silently).
# Output: results/runs/s7tp_rlab_<stamp>/ (job_info.txt, arms/<arm>/{vllm*.log.head,info.txt,c<N>.jsonl,c<N>.json}, bench.md, events.jsonl).
set -euo pipefail
L=/freespace/local/ss5772
if [[ -z "${S7_SNAP:-}" ]]; then SNAP="${L}/s7tp_launcher_$$.sh"; cp "$0" "${SNAP}"; S7_SNAP=1 exec bash "${SNAP}" "$@"; fi   # never run from NFS
HERE=/common/users/ss5772/ddl/telecom_boed; cd "${HERE}"
VENV="${VENV:-${L}/grpo_local/root_ddl-verl-env-20261128/envs/ddl-verl}"; ADAPTER="${ADAPTER:-${L}/grpo_local/sftv2l_e2}"; HF="${HF:-${L}/hf_cache}"
PY=/common/users/ss5772/conda_envs/ddl-telecom/bin/python
REQS="${REQS:-${HERE}/results/runs/s7tp_inputs/requests.jsonl}"; CONCS="${CONCS:-3 8 16}"; EPISODES="${EPISODES:-30}"
MAX_LEN="${MAX_LEN:-20480}"; GPU_UTIL="${GPU_UTIL:-0.90}"; ARMS="${ARMS:-tp2 tp1x2}"; PORT="${PORT:-8741}"
GPUS="${CUDA_VISIBLE_DEVICES:?run as a GPU step (CUDA_VISIBLE_DEVICES unset)}"; IFS=',' read -r G0 G1 <<< "${GPUS}"
[[ -n "${G1:-}" && "$(echo "${GPUS}" | tr ',' '\n' | wc -l)" == 2 ]] || { echo "need exactly 2 GPUs, got ${GPUS}" >&2; exit 2; }
STAMP="$(date +%Y%m%d_%H%M%S)"; NAME="s7tp_rlab_${STAMP}"; OUT="${HERE}/results/runs/${NAME}"; RUN="${L}/telecom_boed/runs/${NAME}"
mkdir -p "${OUT}/arms" "${RUN}/home"; SHORT_TMP="${L}/t$$"; mkdir -p "${SHORT_TMP}"
EVENTS="${OUT}/events.jsonl"
ev() { python3 -I "${HERE}/scripts/run_events.py" emit --out "${EVENTS}" --run "${NAME}" "$@" 2>/dev/null || true; }
[[ -x "${VENV}/bin/python" ]] || { echo "missing ${VENV}" >&2; exit 2; }
[[ -f "${ADAPTER}/adapter_config.json" ]] || { echo "missing ${ADAPTER}" >&2; exit 2; }
[[ -d "${HF}/hub/models--Qwen--Qwen3-8B" ]] || { echo "missing weights under ${HF}" >&2; exit 2; }
[[ -s "${REQS}" ]] || { echo "missing ${REQS} (run scripts/s7_tp_bench_build.py)" >&2; exit 2; }
n_apps=$(nvidia-smi -i "${GPUS}" --query-compute-apps=pid --format=csv,noheader | wc -l)
[[ "${n_apps}" == 0 ]] || { echo "a process already runs on the step's GPUs (${n_apps}); refusing" >&2; nvidia-smi >&2; exit 4; }

export HF_HOME="${HF}" HF_HUB_CACHE="${HF}/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE PYTHONPATH
export HOME="${RUN}/home" VLLM_CONFIG_ROOT="${RUN}/home/.config/vllm" VLLM_DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export TMPDIR="${SHORT_TMP}" NCCL_P2P_DISABLE=1 VLLM_SERVER_DEV_MODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1

PIDS=()
stop_servers() {
  for p in ${PIDS[@]+"${PIDS[@]}"}; do kill -TERM -- "-${p}" 2>/dev/null; done
  for _ in $(seq 1 40); do alive=0; for p in ${PIDS[@]+"${PIDS[@]}"}; do kill -0 "${p}" 2>/dev/null && alive=1; done; [[ ${alive} == 0 ]] && break; sleep 1; done
  for p in ${PIDS[@]+"${PIDS[@]}"}; do kill -KILL -- "-${p}" 2>/dev/null; done
  PIDS=(); sleep 5
}
cleanup() { rc=$?; set +e; trap - EXIT; stop_servers; echo "exit_rc=${rc} wall_s=${SECONDS}" >> "${OUT}/job_info.txt"
  ev --phase step_end exit_rc="${rc}" wall_s="${SECONDS}"; rm -r -f "${RUN}" "${SHORT_TMP}" "${SNAP:-}"; exit "${rc}"; }
trap cleanup EXIT; trap 'exit 143' TERM INT HUP

{ echo "run=${NAME} host=$(hostname) date=$(date -Is) gpus=${GPUS} arms='${ARMS}' concs='${CONCS}' episodes=${EPISODES}"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  "${VENV}/bin/python" -I -c "import importlib.metadata as m,torch;print('vllm',m.version('vllm'),'torch',torch.__version__,'cuda',torch.version.cuda)"
  echo "adapter_md5=$(md5sum "${ADAPTER}/adapter_model.safetensors" | cut -c1-12) reqs=${REQS} reqs_md5=$(md5sum "${REQS}" | cut -c1-12)"
  echo "serving (both arms): max_model_len=${MAX_LEN} gpu_util=${GPU_UTIL} prefix_cache=on seed=0 quant=none lora=sftv2l rank<=64 nccl_p2p=off custom_allreduce=off"
} 2>&1 | tee "${OUT}/job_info.txt"
ev --phase step_start host="$(hostname)" gpus="${GPUS}"

serve() {   # serve <tp> <gpu list> <port> <tag>
  local tp="$1" gl="$2" port="$3" tag="$4"
  local extra=(); [[ "${tp}" == 2 ]] && extra=(--disable-custom-all-reduce)
  CUDA_VISIBLE_DEVICES="${gl}" VLLM_CACHE_ROOT="${RUN}/cache_${ARM}/vllm" XDG_CACHE_HOME="${RUN}/cache_${ARM}/xdg" TRITON_CACHE_DIR="${RUN}/cache_${ARM}/triton" \
  TORCHINDUCTOR_CACHE_DIR="${RUN}/cache_${ARM}/inductor" setsid "${VENV}/bin/python" -m vllm.entrypoints.cli.main serve Qwen/Qwen3-8B --host 127.0.0.1 --port "${port}" \
    --served-model-name Qwen/Qwen3-8B --tensor-parallel-size "${tp}" ${extra[@]+"${extra[@]}"} --max-model-len "${MAX_LEN}" --gpu-memory-utilization "${GPU_UTIL}" \
    --enable-auto-tool-choice --tool-call-parser hermes --enable-prefix-caching --seed 0 \
    --enable-lora --max-lora-rank 64 --lora-modules "sftv2l=${ADAPTER}" > "${RUN}/vllm_${tag}.log" 2>&1 &
  PIDS+=($!)
}
wait_ready() {   # wait_ready <port> <pid>
  for _ in $(seq 1 $(( ${HEALTH_TIMEOUT_S:-1800} / 5 ))); do
    curl -sf "http://127.0.0.1:$1/health" > /dev/null && return 0
    kill -0 "$2" 2>/dev/null || return 1
    sleep 5
  done; return 1
}

run_arm() {
  ARM="$1"; local AD="${OUT}/arms/${ARM}"; mkdir -p "${AD}" "${RUN}/cache_${ARM}"; local urls="" t0=${SECONDS} ok=1 i
  local tags=(a b) ports=("${PORT}")
  ev --phase arm_start arm="${ARM}"
  if [[ "${ARM}" == tp2 ]]; then serve 2 "${G0},${G1}" "${PORT}" a; urls="http://127.0.0.1:${PORT}"
  else serve 1 "${G0}" "${PORT}" a; serve 1 "${G1}" "$((PORT+1))" b; ports+=("$((PORT+1))"); urls="http://127.0.0.1:${PORT},http://127.0.0.1:$((PORT+1))"; fi
  for i in "${!ports[@]}"; do wait_ready "${ports[$i]}" "${PIDS[$i]}" || { ok=0; break; }; done
  for i in "${!ports[@]}"; do head -n 400 "${RUN}/vllm_${tags[$i]}.log" > "${AD}/vllm_${tags[$i]}.log.head" 2>/dev/null; tail -n 60 "${RUN}/vllm_${tags[$i]}.log" > "${AD}/vllm_${tags[$i]}.log.tail" 2>/dev/null; done
  if [[ "${ok}" != 1 ]]; then
    local why="server failed to start; see vllm_*.log.tail"
    local hit; hit=$(grep -hiE "larger than the maximum number of tokens|estimated maximum model length|No available memory|out of memory|OutOfMemory" "${AD}"/vllm_*.log.head "${AD}"/vllm_*.log.tail 2>/dev/null | head -n 2 | tr '\n' ' ' || true)
    [[ -n "${hit}" ]] && why="KV cache / memory: ${hit}"
    echo "ARM ${ARM} CANNOT SERVE at max_model_len=${MAX_LEN} gpu_util=${GPU_UTIL}: ${why}" | tee "${AD}/FAILED.txt" >&2
    ev --phase arm_failed arm="${ARM}"; stop_servers; return 1
  fi
  { echo "arm=${ARM} ready_s=$((SECONDS - t0))"
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed 's/^/gpu_mem_after_load_MiB=/'
    for i in "${!ports[@]}"; do t="${tags[$i]}"
      grep -h -m1 "GPU KV cache size" "${RUN}/vllm_${t}.log" | sed "s/^/kv_${t}: /" || true
      grep -h -m1 "Maximum concurrency" "${RUN}/vllm_${t}.log" | sed "s/^/kvconc_${t}: /" || true
      grep -h -m1 -E "Model loading took|Loading weights took" "${RUN}/vllm_${t}.log" | sed "s/^/load_${t}: /" || true
    done; } > "${AD}/info.txt"
  ev --phase vllm_ready arm="${ARM}" ready_s=$((SECONDS - t0))
  # warmup (cudagraph/LoRA paths), then prefix-cache reset before each measured run
  "${PY}" scripts/s7_tp_bench_client.py --requests "${REQS}" --urls "${urls}" --concurrency 2 --episodes 2 --out-jsonl "${AD}/warm.jsonl" --summary "${AD}/warm.json" --arm "${ARM}-warm" > /dev/null || true
  for c in ${CONCS}; do
    for p in "${ports[@]}"; do curl -s -o /dev/null -w "reset_prefix_cache port ${p}: %{http_code}\n" -X POST "http://127.0.0.1:${p}/reset_prefix_cache" | tee -a "${AD}/info.txt" || true; done
    "${PY}" scripts/s7_tp_bench_client.py --requests "${REQS}" --urls "${urls}" --concurrency "${c}" --episodes "${EPISODES}" --out-jsonl "${AD}/c${c}.jsonl" --summary "${AD}/c${c}.json" --arm "${ARM}" \
      || echo "client failed arm=${ARM} c=${c}" >&2
    ev --phase run_done arm="${ARM}" conc="${c}"
  done
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed 's/^/gpu_mem_after_runs_MiB=/' >> "${AD}/info.txt"
  stop_servers; return 0
}

rc=0
for a in ${ARMS}; do run_arm "${a}" || { rc=5; [[ "${a}" == tp1x2 ]] && echo "TP1_CANNOT_SERVE" >> "${OUT}/job_info.txt"; }; done

OUT="${OUT}" CONCS="${CONCS}" ARMS="${ARMS}" MAX_LEN="${MAX_LEN}" GPU_UTIL="${GPU_UTIL}" EPISODES="${EPISODES}" "${PY}" -I - <<'PYEOF'
import json, os
out = os.environ["OUT"]; concs = os.environ["CONCS"].split(); arms = os.environ["ARMS"].split()
L = ["# s7 TP bench (machine-written)", "", f"max_model_len={os.environ['MAX_LEN']} gpu_util={os.environ['GPU_UTIL']} episodes={os.environ['EPISODES']} (0=all). Same request file and flags in every arm.", "",
     "| arm | conc | requests | errors | wall s | out tok/s | p50 s | p95 s | tok mismatch |", "|---|---|---|---|---|---|---|---|---|"]
f = lambda x, n=2: "n/a" if x is None else f"{x:.{n}f}"
for a in arms:
    if os.path.exists(f"{out}/arms/{a}/FAILED.txt"):
        L.append(f"| {a} | all | - | - | - | - | - | - | **{open(f'{out}/arms/{a}/FAILED.txt').read().strip()[:200]}** |"); continue
    for c in concs:
        p = f"{out}/arms/{a}/c{c}.json"
        if not os.path.exists(p): L.append(f"| {a} | {c} | missing | | | | | | |"); continue
        s = json.load(open(p))
        L.append(f"| {a} | {c} | {s['requests']} | {s['errors']} | {f(s['wall_s'],1)} | {f(s['out_tok_per_s'],1)} | {f(s['latency_p50_s'],3)} | {f(s['latency_p95_s'],3)} | {s['token_count_mismatch']} |")
L += ["", "## Per-arm load info (GPU memory after load, KV cache from vLLM log)", ""]
for a in arms:
    p = f"{out}/arms/{a}/info.txt"
    L += [f"### {a}", "```", open(p).read().strip() if os.path.exists(p) else "no info (arm did not load)", "```"]
open(f"{out}/bench.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
PYEOF
exit "${rc}"
