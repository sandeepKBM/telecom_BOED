#!/bin/bash
# [telecom_boed] Resume of the t40 BASE arm (user ruling 2026-11-30: run the 41 missing episodes so the arm reaches 160). Based on
# scripts/rlab_sftv2l_eval_v2.sh (immutable); serving flags are identical to scripts/ilabu_quant_eval_v3.sh, which produced the original arm
# (vLLM 0.31.0, TP 2, --disable-custom-all-reduce, max-model-len 32768, gpu util 0.90, prefix caching, seed 0, hermes, NCCL P2P off,
# LoRA sftv2l served but unused: the base arm's llm is Qwen/Qwen3-8B). A step inside the ss5772 GPU hold on rlab1 (2x RTX 4500 Ada).
#
# What it does: seeds the NEW node-local tau2 data dir with the ORIGINAL results.json under the ORIGINAL save_to name, sets TAU2_RESUME=1
# (tau2 auto_resume skips the (trial, task, seed) triples already in results.json), and runs the ORIGINAL config through launch_v2 --config
# (eval_final: true in the config is the test-40 guard, exactly as the original run). The original sidecar is copied into the new run's
# sidecar.jsonl first (the agent appends), so the new run dir holds the MERGED results.json (160) and sidecar.jsonl for guess_eval_v2.
# The original run dir is only read, never written.
#
# Usage: RESUME_FROM=/common/users/ss5772/ddl/telecom_boed/results/runs/t40_base_guess_ilabu_20261130_144431 \
#   cdx-agent --run --detach --gpus 2 --gpu-mem 24G --cpus 16 --mem 96G --time 03:00:00 --name t40resume -- bash scripts/rlab_t40_resume_v1.sh
# Args: [CFG] default configs/runs/t40_base_guess.yaml. Knobs: PORT (8741), HEALTH_TIMEOUT_S (1800), TAU2_TIMEOUT_S (9000), VENV, ADAPTER, HF.
#   DRYRUN=1: only validate RESUME_FROM + config and print the missing task/trial pairs (CPU, no GPU needed), then exit.
# Output: results/runs/<cfg name>_resume_rlab_<stamp>/ (job_info.txt, results.json merged, run_meta.json, sidecar.jsonl merged, simulations/, tails, events.jsonl).
set -euo pipefail
CFG="${1:-configs/runs/t40_base_guess.yaml}"
HERE=/common/users/ss5772/ddl/telecom_boed; REPO="$(dirname "${HERE}")"; cd "${HERE}"
RESUME_FROM="${RESUME_FROM:?RESUME_FROM=<original run dir>}"
ENVS=/common/users/ss5772/conda_envs; PY="${ENVS}/ddl-telecom/bin/python"
[[ -f "${CFG}" ]] || { echo "missing ${CFG}" >&2; exit 2; }
[[ -f "${RESUME_FROM}/results.json" && -f "${RESUME_FROM}/run_meta.json" && -f "${RESUME_FROM}/sidecar.jsonl" ]] || { echo "RESUME_FROM needs results.json, run_meta.json, sidecar.jsonl" >&2; exit 2; }

# Validate the original run vs the config, print the missing (trial, task) pairs. Prints ORIG_SAVE_TO=<name> on the last line.
CHECK="$("${PY}" -I - "${RESUME_FROM}" "${CFG}" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
d, cfg = Path(sys.argv[1]), Path(sys.argv[2])
meta = json.loads((d / "run_meta.json").read_text()); res = json.loads((d / "results.json").read_text())
rc = meta["run_config"]; text = cfg.read_text()
assert rc["sha256"] == hashlib.sha256(text.encode()).hexdigest(), "config file differs from the one the original run used (sha256)"
assert rc["spec"]["eval_final"] is True and rc["spec"]["split"] == "test", "original was not a test-40 eval_final run"
nt = res["info"]["num_trials"]; tasks = [t["id"] for t in res["tasks"]]
done = {(s["trial"], s["task_id"], s["seed"]) for s in res["simulations"]}
seeds = {}
for s in res["simulations"]:
    assert seeds.setdefault(s["trial"], s["seed"]) == s["seed"]
assert len(seeds) == nt, "a trial has no finished episode, its seed is unknown"
missing = [(t, tid) for t in range(nt) for tid in tasks if (t, tid, seeds[t]) not in done]
assert len(done) + len(missing) == nt * len(tasks) and len(done) == len(res["simulations"]), "duplicate or foreign episodes in results.json"
print(f"episodes_done={len(done)} planned={nt * len(tasks)} missing={len(missing)}")
for t, tid in missing:
    print(f"missing trial={t} task={tid}")
print("ORIG_SAVE_TO=" + meta["save_to"])
PYEOF
)"
echo "${CHECK}" | grep -v '^ORIG_SAVE_TO=' | head -60
ORIG_SAVE_TO="$(echo "${CHECK}" | sed -n 's/^ORIG_SAVE_TO=//p')"; [[ -n "${ORIG_SAVE_TO}" ]] || { echo "check failed" >&2; exit 2; }
[[ "${DRYRUN:-0}" == 1 ]] && { echo "DRYRUN: ok, would resume ${ORIG_SAVE_TO}"; exit 0; }

L=/freespace/local/ss5772
VENV="${VENV:-${L}/grpo_local/root_ddl-verl-env-20261128/envs/ddl-verl}"; ADAPTER="${ADAPTER:-${L}/grpo_local/sftv2l_e2}"; HF="${HF:-${L}/hf_cache}"
TAU2=/common/users/ss5772/external/tau2-bench; TAU2_SHA=4ce7c0397c1eb65c9bbe59aeacfe1ca44a1cd699
PORT="${PORT:-8741}"; GPUS="${CUDA_VISIBLE_DEVICES:?run as a GPU step (CUDA_VISIBLE_DEVICES unset)}"
STAMP="$(date +%Y%m%d_%H%M%S)"; NAME="$(basename "${CFG}" .yaml)_resume_rlab_${STAMP}"; RUN="${L}/telecom_boed/runs/${NAME}"; OUT="${HERE}/results/runs/${NAME}"
[[ "$(realpath "${OUT}")" != "$(realpath "${RESUME_FROM}")" ]] || { echo "new run dir must differ from RESUME_FROM" >&2; exit 2; }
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
  rm -r -f "${RUN}" "${SHORT_TMP}"   # own run dir + caches; staged env/weights/adapter and RESUME_FROM are kept
  exit "${rc}"
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

{ echo "run=${NAME} host=$(hostname) date=$(date -Is) cfg=${CFG} gpus=${GPUS} mode=resume resume_from=${RESUME_FROM} orig_save_to=${ORIG_SAVE_TO}"
  echo "provenance: the first $(echo "${CHECK}" | sed -n 's/^episodes_done=\([0-9]*\).*/\1/p') episodes of results.json ran on ilabu (RTX A4000, ${RESUME_FROM##*/}); the remaining $(echo "${CHECK}" | sed -n 's/.*missing=\([0-9]*\)$/\1/p' | head -1) episodes run here on rlab1 (RTX 4500 Ada). GPU type differs inside one arm."
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  "${VENV}/bin/python" -I -c "import importlib.metadata as m,torch;print('vllm',m.version('vllm'),'torch',torch.__version__,'cuda',torch.version.cuda)"
  echo "tau2_sha=$(git -C "${TAU2}" rev-parse HEAD) adapter_md5=$(md5sum "${ADAPTER}/adapter_model.safetensors" | cut -c1-12)"
  echo "serving: nccl_p2p=off custom_allreduce=off tp=2 max_model_len=32768 gpu_util=0.90 prefix_cache=on seed=0 quant=none lora=sftv2l rank<=64"
  echo "${CHECK}" | grep '^episodes_done='
} 2>&1 | tee "${OUT}/job_info.txt"
ev --phase step_start host="$(hostname)" gpus="${GPUS}" mode=resume

t0=${SECONDS}
setsid "${VENV}/bin/python" -m vllm.entrypoints.cli.main serve Qwen/Qwen3-8B --host 127.0.0.1 --port "${PORT}" --served-model-name Qwen/Qwen3-8B \
  --tensor-parallel-size 2 --disable-custom-all-reduce --max-model-len 32768 --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice --tool-call-parser hermes --enable-prefix-caching --seed 0 \
  --enable-lora --max-lora-rank 64 --lora-modules "sftv2l=${ADAPTER}" > "${RUN}/vllm.log" 2>&1 &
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
# seed the resume state: ORIGINAL results.json under the ORIGINAL save_to name; original sidecar as the start of the appended sidecar
mkdir -p "${RUN}/tau2_data/simulations/${ORIG_SAVE_TO}"
cp "${RESUME_FROM}/results.json" "${RUN}/tau2_data/simulations/${ORIG_SAVE_TO}/results.json"
cp "${RESUME_FROM}/sidecar.jsonl" "${RUN}/sidecar.jsonl"
export TAU2_DATA_DIR="${RUN}/tau2_data" PYTHONPATH="${REPO}" VLLM_API_BASE="http://127.0.0.1:${PORT}/v1" TAU2_SAVE_TO="${ORIG_SAVE_TO}" TAU2_RESUME=1 TELECOM_RUN_DIR="${RUN}"
t1=${SECONDS}; set +e
setsid timeout -k 30 "${TAU2_TIMEOUT_S:-9000}" "${ENVS}/ddl-telecom/bin/python" -m telecom_boed.tau2_ext.launch_v2 --config "${CFG}" > "${RUN}/tau2.log" 2>&1 &
TPID=$!; wait "${TPID}"; rc=$?; TPID=
set -e
echo "tau2_rc=${rc} tau2_wall_s=$((SECONDS - t1))" | tee -a "${OUT}/job_info.txt"
exit "${rc}"
