#!/bin/bash
# [telecom_boed] S5 local GRPO smoke, step 2 (rlab/ilab node, 2 or 4 GPUs; launch with cdx-agent --run --gpus N ... -- bash this-file):
# the Perlmutter path of slurm/grpo_pm_v9.sbatch (same verl config, agent loop, vLLM shim, env pack, vLLM TP=2 + FSDP actor; replicas = NGPUS/2)
# with a small base model and a fresh LoRA from scripts/grpo_local_stage_v1.sh. Tests the pipeline, not 8B memory or speed.
# Knobs: ROOT, HF_HOME, MODEL_DIR, ADAPTER (stage output; unset ROOT = run the stage script on this node first), CONFIG (s5_grpo_smoke_mem_d), TAG (local_smoke), STEPS (1),
#   BATCH (2), N (4), SHIM (vllm031_v4), DEBUG (1: S5_TRACE + watchdog), RAY_CPUS (24), DATA (results/grpo_tasks/smoke/s5_smoke_smoke.jsonl).
# Outputs: node-local /freespace/local/ss5772/grpo_local/out/<TAG>_<stamp>/ (ckpt stays there); logs, episodes and samplers are copied
#   to results/grpo_local/<TAG>_<stamp>/.
set -euo pipefail
if [[ -z "${ROOT:-}" ]]; then  # stage on this node first (idempotent; see scripts/grpo_local_stage_v1.sh)
  eval "$(bash /common/users/ss5772/ddl/telecom_boed/scripts/grpo_local_stage_v1.sh)"
fi
: "${ROOT:?}"; : "${HF_HOME:?}"; : "${MODEL_DIR:?}"; : "${ADAPTER:?}"
[[ -f "${ROOT}/.ok" ]] || { echo "env root ${ROOT} not staged (.ok missing)" >&2; exit 2; }
PKG=/common/users/ss5772/ddl/telecom_boed
L=/freespace/local/ss5772/grpo_local
CONFIG="${CONFIG:-s5_grpo_smoke_mem_d}"; SHIM="${SHIM:-vllm031_v4}"; TAG="${TAG:-local_smoke}"
STEPS="${STEPS:-1}"; BATCH="${BATCH:-2}"; N="${N:-4}"
DATA="${DATA:-${PKG}/results/grpo_tasks/smoke/s5_smoke_smoke.jsonl}"
STAMP="$(date +%Y%m%d_%H%M%S)"; OUT="${L}/out/${TAG}_${STAMP}"; KEEP="${PKG}/results/grpo_local/${TAG}_${STAMP}"
NGPUS="${NGPUS:-$(echo "${CUDA_VISIBLE_DEVICES:?no CUDA_VISIBLE_DEVICES}" | tr "," "\n" | wc -l)}"  # GPUs this job sees; vLLM TP stays at the config's value (2)
if (( (BATCH * N) % NGPUS != 0 )); then echo "BATCH*N must be divisible by ${NGPUS} GPUs" >&2; exit 2; fi
NODE_CACHE="${L}/job_${SLURM_JOB_ID:-$$}"; mkdir -p "${NODE_CACHE}/home" "${NODE_CACHE}/tmp" "${OUT}" "${KEEP}"
export HOME="${NODE_CACHE}/home" TMPDIR="${NODE_CACHE}/tmp" XDG_CACHE_HOME="${NODE_CACHE}/xdg" TRITON_CACHE_DIR="${NODE_CACHE}/triton" \
       TORCHINDUCTOR_CACHE_DIR="${NODE_CACHE}/inductor" RAY_TMPDIR="/tmp/ss5772_r${SLURM_JOB_ID:-$$}"  # short: AF_UNIX paths <= 107 bytes
trap 'rm -rf "${NODE_CACHE}" "${RAY_TMPDIR}"' EXIT
export HF_HOME HF_HUB_CACHE="${HF_HOME}/hub" HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub" TRANSFORMERS_CACHE="${HF_HOME}/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1  # override the profile's /filer cache vars
PY=${ROOT}/envs/ddl-verl/bin/python
cp -r /common/users/ss5772/external/tau2-bench/data "${NODE_CACHE}/tau2_data"; export TAU2_DATA_DIR="${NODE_CACHE}/tau2_data"
cp -r "${PKG}/src" "${NODE_CACHE}/pkgsrc"; cp -r "${PKG}/shims/${SHIM}" "${NODE_CACHE}/shim"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 DO_NOT_TRACK=1 VLLM_USE_V1=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_DEBUG=WARN RAY_DEDUP_LOGS=0
export PYTHONPATH="${NODE_CACHE}/shim:${NODE_CACHE}/pkgsrc:${ROOT}/ext/tau2-bench/src:${ROOT}/envs/ddl-verl-tau2extra:${ROOT}/src/verl-ddl"
if [[ "${DEBUG:-1}" == "1" ]]; then export S5_TRACE=1 S5_LORA_DEBUG=1 S5_WD_PERIOD="${S5_WD_PERIOD:-120}"; fi
mkdir -p "${RAY_TMPDIR}"
ARGS=(--config-path "${PKG}/configs/verl" --config-name "${CONFIG}"
  data.train_files="${DATA}" data.val_files="${DATA}" data.train_batch_size="${BATCH}"
  actor_rollout_ref.model.path="${MODEL_DIR}" actor_rollout_ref.model.lora_adapter_path="${ADAPTER}"
  actor_rollout_ref.actor.ppo_mini_batch_size="${BATCH}" actor_rollout_ref.rollout.n="${N}"
  actor_rollout_ref.rollout.agent.agent_loop_config_path="${PKG}/configs/verl/agent_loops_tau2.yaml"
  trainer.total_training_steps="${STEPS}" trainer.experiment_name="${TAG}" trainer.default_local_dir="${OUT}/ckpt"
  trainer.rollout_data_dir="${OUT}/rollouts" telecom_s5.episode_dir="${OUT}/episodes"
  trainer.n_gpus_per_node="${NGPUS}" ray_kwargs.ray_init.num_cpus="${RAY_CPUS:-24}")
{
  echo "node=$(hostname) job=${SLURM_JOB_ID:-} ulimit_u=$(ulimit -u) root=${ROOT} model=${MODEL_DIR} adapter=${ADAPTER} config=${CONFIG} shim=${SHIM} steps=${STEPS} batch=${BATCH} n=${N}"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  "${PY}" -c "import importlib.metadata as m, importlib.util as u, sys; print(sys.executable, 'verl at', u.find_spec('verl').origin, *[f'{p} {m.version(p)}' for p in ('torch','vllm','verl','peft','transformers','ray')])"
  echo "${PY} -m verl.trainer.main_ppo ${ARGS[*]}"
} 2>&1 | tee "${KEEP}/job_info.txt"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv,noheader -l 10 > "${KEEP}/gpu.csv" 2>&1 &
S1=$!
( while sleep 10; do echo "$(date +%s),$(ps -L -u "$(id -u)" --no-headers | wc -l),$(free -m | awk '/^Mem:/{print $3}')"; done ) > "${KEEP}/tasks_mem.csv" 2>&1 &
S2=$!
echo "[local] start=$(date -Is)"
set +e
"${PY}" -m verl.trainer.main_ppo "${ARGS[@]}" > "${KEEP}/main.log" 2>&1; rc=$?
set -e
kill "${S1}" "${S2}" 2>/dev/null || true
cp -r "${OUT}/episodes" "${KEEP}/" 2>/dev/null || true
echo "[local] end=$(date -Is) rc=${rc} episodes=$(ls "${OUT}/episodes" 2>/dev/null | wc -l) out=${KEEP}"
exit ${rc}
