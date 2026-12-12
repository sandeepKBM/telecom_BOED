#!/bin/bash
# v13 = v12 with the Ray temp dir base from RAY_TMP_BASE (default /tmp), for nodes whose /tmp has a small per-user quota (rlab6: 2 GB). v12 header follows.
# v12 = v11 + entry split_main_v8 (merged push drops tied lm_head.weight; arm A on tied models) + pass check s5_split_check_v3.py. v11 header follows.
# v11 = v10 with the node-local base dir from LOCAL_BASE (default /freespace/local/ss5772) and staging by grpo_local_stage_v2.sh. v10 header follows.
# v10 = v9 + entry split_main_v7 (rollout dump executor; verl one-step-off trainer never creates it). v9 header follows.
# v9 = v8 + agent loops agent_loops_tau2_v4.yaml (tau2_agent_loop_v3: both names stay on the v2 loop) + the adapter checkpoint manager
# only for adapter sync (config _b); config _a keeps verl's default manager (the adapter manager refuses without S5_ADAPTER_SYNC=1). v8 header follows.
# v8 = v7 + agent loops agent_loops_tau2_v3.yaml when EXCL=1 (rows say agent_name tau2_telecom) + ++checkpoint_manager_class
# (config s5_grpo_split_a has no such key: plain override failed with "not in struct"). v7 header follows.
# v7 = v6 + entry split_main_v6 (padded sentinel) + node cache and Ray tmp named per launcher process (a killed step left job_<hold>/pkgsrc
# behind; the next step copied into pkgsrc/src and imported the stale code). v6 header follows.
# v6 = v5 (unchanged) + estimator grpo_excl_flat by default (ADV=grpo_excl_flat|grpo_excl; used when EXCL=1) and entry split_main_v5 (flat and <2-valid groups get response_mask 0
#   after compute_advantage, the actor update is skipped if every group is dropped, s5/flat_* metrics; user ruling 2026-12-01; see src/telecom_boed/learn/grpo_adv_v3.py). Everything else as v5.
# v5 = v4 (unchanged) + working defaults + preflight + fixes from the GRPO-path review. Changes:
#  * SHIM default vllm031_v14 (bucket patch restores the previous allocator setting; per-push [s5ck] checksums via lora_ckpt_sync_v3), entry split_main_v5
#    (registers adv estimator grpo_excl, logs s5/eval_error, s5/stream_error), rollout.checkpoint_manager_class -> lora_ckpt_sync_v3 (v2 manager), pass check scripts/s5_split_check_v2.py.
#  * errored episodes (grader error / stream error) are EXCLUDED from group mean+std and the loss: EXCL=1 (default) sets agent loop tau2_telecom_v2 (configs/verl/agent_loops_tau2_v2.yaml),
#    algorithm.adv_estimator=grpo_excl. EXCL=0 = the v4 behaviour (errored = reward 0 / stream_error masked).
#  * DATA default results/grpo_tasks/smoke/s5_smoke.jsonl (20 rows; v4's 2-row file gave zero batches with BATCH=4 + drop_last). S5_FUSED_TEMP defaults to 1 (the split configs use fused kernels).
#  * preflight (scripts/s5_preflight_v1.sh) refuses: fused kernels without S5_FUSED_TEMP=1, a shim without the DTensor gather, DATA rows < BATCH, CONFIG s5_grpo_split_a with a TAG
#    that is not local_smoke* / sync_baseline* (A is a sync-bytes baseline only: its customer simulator is the policy).
#  * thread cuts that fixed the ulimit -u 2000 crash (peak 1210 threads locally): hydra reward.num_workers=1 and +ray_kwargs.ray_init.include_dashboard=false are defaults.
#  * SPLIT_EXPANDABLE=0|1 (default 0): PYTORCH_CUDA_ALLOC_CONF is UNSET for the whole run (v4 set expandable_segments:True). Reason: toggling the allocator inside the shim's IPC-bucket
#    patch did not stop `pidfd_getfd: Operation not permitted` in try 8; with expandable segments the CUDA-IPC export is an fd. This changes the TRAINER's allocator mode (possible
#    memory fragmentation / a little more peak memory), not numerics. Logged in job_info.txt. =1 restores the v4 setting.
# v4 header follows.
# v4 = v3 + two OPT-IN weight-push switches (both default off = v3 behaviour): S5_SYNC_DTYPE=fp8 (LoRA tensors cross as float8_e4m3fn + per-tensor scale,
#   receiver upcasts; CHANGES the numbers the rollout sees, see src/telecom_boed/learn/lora_ckpt_sync_v2.py) and S5_SYNC_EVERY=k (push only when step <= 1 or
#   step % k == 0). Entry split_main_v3, SHIM default vllm031_v13, rollout.checkpoint_manager_class -> lora_ckpt_sync_v2. After the run it also writes
#   <KEEP>/comm_report.md/.json (scripts/s5_comm_report.py). Under fp8 the passcheck rx==tx lora_B_abs rule is expected to fail; under every>1 the
#   "one [s5sync] line per step" rule counts skipped steps as missing. Both are expected, not run failures.
# v3 (shim v12: IPC bucket without expandable segments, fixes pidfd_getfd EPERM). v2 of grpo_local_split_v1.sh: entry split_main_v2 (module-level worker class, fixes the cloudpickle failure), RAY_CPUS default 24 (SplitTaskRunner needs 10 CPUs).
# [telecom_boed] S5 local GRPO smoke, SPLIT trainer/rollout (copy of grpo_local_smoke_v5.sh; v5 itself is unchanged). One node, 2 GPUs: GPU 1 = trainer pool
# (FSDP2 actor only), GPU 2 = rollout pool (vLLM only, TP=1). Entry: python -m telecom_boed.learn.split_main_v6 (verl one-step-off-policy trainer, our actor worker).
# Launch with cdx-agent --run --gpus 2 ... -- env CONFIG=... bash this-file (see slurm/grpo_local_split_ab_v1.sh for the A-then-B pair).
# Knobs (as v5, plus): CONFIG (s5_grpo_split_a = merged sync; s5_grpo_split_b = adapter-only sync), SHIM (vllm031_v12), NTRAIN (1), NROLL (1), TP (1),
#   S5_ADAPTER_SYNC is set by the config name (1 for _b, 0 for _a), CUPY_DIR (optional dir with a cupy install, prepended to PYTHONPATH),
#   LAYERED (false), BATCH (4), N (4), STEPS (3). The NCCL checkpoint engine imports cupy at module load: the script stops with rc 2 if `import cupy` fails.
# After the run it prints `[passcheck]` lines from scripts/s5_split_check.py (MODE full for _a, adapter for _b); the script's exit code is the run's rc.
# Outputs as v5: node-local out dir; logs/episodes copied to results/grpo_local/<TAG>_<stamp>/ (main.log, job_info.txt, passcheck.txt).
set -euo pipefail
if [[ -z "${ROOT:-}" ]]; then  # stage on this node first (idempotent; see scripts/grpo_local_stage_v1.sh)
  eval "$(bash /common/users/ss5772/ddl/telecom_boed/scripts/grpo_local_stage_v2.sh)"
fi
: "${ROOT:?}"; : "${HF_HOME:?}"; : "${MODEL_DIR:?}"; : "${ADAPTER:?}"
[[ -f "${ROOT}/.ok" ]] || { echo "env root ${ROOT} not staged (.ok missing)" >&2; exit 2; }
PKG=/common/users/ss5772/ddl/telecom_boed
L="${LOCAL_BASE:-/freespace/local/ss5772}/grpo_local"
CONFIG="${CONFIG:-s5_grpo_split_a}"; SHIM="${SHIM:-vllm031_v14}"; TAG="${TAG:-local_smoke_split}"
STEPS="${STEPS:-3}"; BATCH="${BATCH:-4}"; N="${N:-4}"
NTRAIN="${NTRAIN:-1}"; NROLL="${NROLL:-1}"
if [[ "${CONFIG}" == *_b ]]; then MODE=adapter; ADAPTER_SYNC=1; else MODE=full; ADAPTER_SYNC=0; fi  # config _b = adapter-only sync (needs the shim patch)
DATA="${DATA:-${PKG}/results/grpo_tasks/smoke/s5_smoke.jsonl}"
EXCL="${EXCL:-1}"; ADV="${ADV:-grpo_excl_flat}"; SPLIT_EXPANDABLE="${SPLIT_EXPANDABLE:-0}"
S5_FUSED_TEMP="${S5_FUSED_TEMP:-1}"; export S5_FUSED_TEMP
source "${PKG}/scripts/s5_preflight_v1.sh"; s5_preflight "${PKG}" "${CONFIG}" "${TAG}" "${SHIM}" "${DATA}" "${BATCH}" python3 "${EXTRA:-}" || exit 2
[[ "${ADV}" == grpo_excl_flat || "${ADV}" == grpo_excl ]] || { echo "ADV must be grpo_excl_flat or grpo_excl" >&2; exit 2; }
[[ "${EXCL}" =~ ^[01]$ && "${SPLIT_EXPANDABLE}" =~ ^[01]$ ]] || { echo "EXCL and SPLIT_EXPANDABLE must be 0 or 1" >&2; exit 2; }
STAMP="$(date +%Y%m%d_%H%M%S)"; OUT="${L}/out/${TAG}_${STAMP}"; KEEP="${PKG}/results/grpo_local/${TAG}_${STAMP}"
TP="${TP:-1}"
NGPUS="${NGPUS:-$(echo "${CUDA_VISIBLE_DEVICES:?no CUDA_VISIBLE_DEVICES}" | tr "," "\n" | wc -l)}"
if (( NGPUS != NTRAIN + NROLL )); then echo "job sees ${NGPUS} GPUs, need NTRAIN+NROLL=$((NTRAIN+NROLL))" >&2; exit 2; fi
if (( NROLL % TP != 0 )); then echo "NROLL ${NROLL} not divisible by TP ${TP}" >&2; exit 2; fi
if (( (BATCH * N) % NTRAIN != 0 )); then echo "BATCH*N must be divisible by ${NTRAIN} trainer GPUs" >&2; exit 2; fi
NODE_CACHE="${L}/j${SLURM_JOB_ID:-0}_$$"; mkdir -p "${NODE_CACHE}/home" "${NODE_CACHE}/tmp" "${OUT}" "${KEEP}"
export HOME="${NODE_CACHE}/home" TMPDIR="${NODE_CACHE}/tmp" XDG_CACHE_HOME="${NODE_CACHE}/xdg" TRITON_CACHE_DIR="${NODE_CACHE}/triton" \
       TORCHINDUCTOR_CACHE_DIR="${NODE_CACHE}/inductor" RAY_TMPDIR="${RAY_TMP_BASE:-/tmp}/ss5772_r$$"  # short: AF_UNIX paths <= 107 bytes
trap 'rm -rf "${NODE_CACHE}" "${RAY_TMPDIR}"' EXIT
export HF_HOME HF_HUB_CACHE="${HF_HOME}/hub" HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub" TRANSFORMERS_CACHE="${HF_HOME}/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1  # override the profile's /filer cache vars
PY=${ROOT}/envs/ddl-verl/bin/python
cp -r /common/users/ss5772/external/tau2-bench/data "${NODE_CACHE}/tau2_data"; export TAU2_DATA_DIR="${NODE_CACHE}/tau2_data"
cp -r "${PKG}/src" "${NODE_CACHE}/pkgsrc"; cp -r "${PKG}/shims/${SHIM}" "${NODE_CACHE}/shim"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 DO_NOT_TRACK=1 VLLM_USE_V1=1
if [[ "${SPLIT_EXPANDABLE}" == 1 ]]; then export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; else unset PYTORCH_CUDA_ALLOC_CONF; fi
export NCCL_DEBUG=WARN RAY_DEDUP_LOGS=0
# v2: v1 reached 1992 of 2000 user threads ~10 s after ray.init (24 prestarted workers): no prestart, 1 gRPC server thread
export RAY_enable_worker_prestart=0 RAY_prestart_worker_first_driver=0 RAY_num_server_call_thread=1 RAY_core_worker_num_server_call_thread=1
export PYTHONPATH="${NODE_CACHE}/shim:${NODE_CACHE}/pkgsrc:${ROOT}/ext/tau2-bench/src:${ROOT}/envs/ddl-verl-tau2extra:${ROOT}/src/verl-ddl${CUPY_DIR:+:${CUPY_DIR}}"
export S5_ADAPTER_SYNC="${ADAPTER_SYNC}"
export S5_SYNC_DTYPE="${S5_SYNC_DTYPE:-}" S5_SYNC_EVERY="${S5_SYNC_EVERY:-1}"
case "${S5_SYNC_DTYPE}" in ""|bf16|native|off|fp8) ;; *) echo "S5_SYNC_DTYPE=${S5_SYNC_DTYPE}: use fp8 or leave unset" >&2; exit 2;; esac
[[ "${S5_SYNC_EVERY}" =~ ^[1-9][0-9]*$ ]] || { echo "S5_SYNC_EVERY=${S5_SYNC_EVERY}: need an integer >= 1" >&2; exit 2; }
if [[ "${S5_SYNC_DTYPE}" == fp8 && "${ADAPTER_SYNC}" != 1 ]]; then echo "[split] S5_SYNC_DTYPE=fp8 is ignored for config ${CONFIG} (merged sync)" >&2; fi
if ! "${PY}" -c "import cupy; print('cupy', cupy.__version__)"; then echo "[split] cupy missing in ${PY}: the nccl checkpoint engine cannot load. Install it into a node-local overlay and pass CUPY_DIR=<dir> (see report); not installing into the pack." >&2; exit 2; fi
if [[ "${DEBUG:-1}" == "1" ]]; then export S5_TRACE=1 S5_LORA_DEBUG=1 S5_WD_PERIOD="${S5_WD_PERIOD:-120}"; fi
mkdir -p "${RAY_TMPDIR}" "${OUT}/mem"; export S5_MEM_DIR="${OUT}/mem"
ARGS=(--config-path "${PKG}/configs/verl" --config-name "${CONFIG}"
  data.train_files="${DATA}" data.val_files="${DATA}" data.train_batch_size="${BATCH}"
  actor_rollout_ref.model.path="${MODEL_DIR}" actor_rollout_ref.model.lora_adapter_path="${ADAPTER}"
  actor_rollout_ref.actor.ppo_mini_batch_size="${BATCH}" actor_rollout_ref.rollout.n="${N}"
  actor_rollout_ref.rollout.agent.agent_loop_config_path="${PKG}/configs/verl/agent_loops_tau2$([[ "${EXCL}" == 1 ]] && echo _v4).yaml"
  trainer.total_training_steps="${STEPS}" trainer.experiment_name="${TAG}" trainer.default_local_dir="${OUT}/ckpt"
  trainer.rollout_data_dir="${OUT}/rollouts" telecom_s5.episode_dir="${OUT}/episodes"
  trainer.n_gpus_per_node="${NTRAIN}" rollout.n_gpus_per_node="${NROLL}" ray_kwargs.ray_init.num_cpus="${RAY_CPUS:-24}" actor_rollout_ref.rollout.agent.num_workers="${AGENT_WORKERS:-2}" actor_rollout_ref.rollout.tensor_model_parallel_size="${TP:-2}" actor_rollout_ref.rollout.layered_summon="${LAYERED:-false}")
if [[ "${ADAPTER_SYNC}" == 1 ]]; then ARGS+=(actor_rollout_ref.rollout.checkpoint_manager_class=telecom_boed.learn.lora_ckpt_sync_v3.CheckpointEngineManager); fi
ARGS+=(reward.num_workers=1 +ray_kwargs.ray_init.include_dashboard=false)   # v5 thread cuts (ulimit -u 2000)
if [[ "${EXCL}" == 1 ]]; then ARGS+=(actor_rollout_ref.rollout.agent.default_agent_loop=tau2_telecom_v2 algorithm.adv_estimator=${ADV}); fi
read -r -a _EXTRA <<< "${EXTRA:-}"; ARGS+=("${_EXTRA[@]}")
{
  echo "node=$(hostname) job=${SLURM_JOB_ID:-} ulimit_u=$(ulimit -u) root=${ROOT} model=${MODEL_DIR} adapter=${ADAPTER} config=${CONFIG} mem_log=${S5_MEM_LOG:-0} snap=${S5_MEM_SNAPSHOT:-0} fused_temp=${S5_FUSED_TEMP:-0} debug_reward=${S5_DEBUG_REWARD:-} tp=${TP} layered=${LAYERED:-false} ntrain=${NTRAIN} nroll=${NROLL} adapter_sync=${ADAPTER_SYNC} mode=${MODE} shim=${SHIM} excl=${EXCL} adv=${ADV} split_expandable=${SPLIT_EXPANDABLE} alloc_conf=${PYTORCH_CUDA_ALLOC_CONF:-<unset>} fused_temp=${S5_FUSED_TEMP} data=${DATA} steps=${STEPS} batch=${BATCH} n=${N}"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  "${PY}" -c "import importlib.metadata as m, importlib.util as u, sys; print(sys.executable, 'verl at', u.find_spec('verl').origin, *[f'{p} {m.version(p)}' for p in ('torch','vllm','verl','peft','transformers','ray')])"
  echo "sync_dtype=${S5_SYNC_DTYPE:-native} sync_every=${S5_SYNC_EVERY}"
  echo "${PY} -m telecom_boed.learn.split_main_v8 ${ARGS[*]}"
} 2>&1 | tee "${KEEP}/job_info.txt"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv,noheader -l 10 > "${KEEP}/gpu.csv" 2>&1 &
S1=$!
echo "[local] start=$(date -Is)"
set +e
"${PY}" -m telecom_boed.learn.split_main_v8 "${ARGS[@]}" > "${KEEP}/main.log" 2>&1 &
MAIN=$!
tree() { local c; for c in $(pgrep -P "$1"); do tree "${c}"; done; echo "$1"; }  # this run's process tree only
# v2 thread guard: sample user threads every 10 s; above 1700 save a per-process breakdown once; >= 1950 for 6 samples = stop the run
( hi=0; snap=0; while sleep 10; do t=$(ps -L -u "$(id -u)" --no-headers | wc -l); echo "$(date +%s),${t},$(free -m | awk '/^Mem:/{print $3}')"
    if (( t > 1700 && snap == 0 )); then ps -u "$(id -u)" -o pid=,nlwp=,args= --sort=-nlwp | cut -c1-200 > "${KEEP}/threads_peak.txt"; snap=1; fi
    if (( t >= 1950 )); then hi=$((hi+1)); else hi=0; fi
    if (( hi >= 6 )); then echo "[guard] threads ${t} >= 1950 for 60 s: stopping" >&2; T=$(tree "${MAIN}"); kill -TERM ${T} 2>/dev/null; sleep 20; kill -KILL ${T} 2>/dev/null; break; fi
  done ) > "${KEEP}/tasks_mem.csv" 2>"${KEEP}/guard.log" &
S2=$!
wait "${MAIN}"; rc=$?
set -e
kill "${S1}" "${S2}" 2>/dev/null || true
cp -r "${OUT}/episodes" "${KEEP}/" 2>/dev/null || true
cp "${OUT}"/mem/*.json "${KEEP}/" 2>/dev/null || true
python3 -I "${PKG}/scripts/s5_mem_report.py" "${KEEP}" > "${KEEP}/mem_report.md" 2>&1 || true
echo "[local] end=$(date -Is) rc=${rc} episodes=$(ls "${OUT}/episodes" 2>/dev/null | wc -l) out=${KEEP}"
python3 -I "${PKG}/scripts/s5_comm_report.py" "${KEEP}" > /dev/null 2>&1 || true
python3 -I "${PKG}/scripts/s5_split_check_v3.py" "${KEEP}/main.log" "${MODE}" "${STEPS}" "${rc}" 2>&1 | tee "${KEEP}/passcheck.txt" || true
exit ${rc}
