#!/bin/bash
# v5 = v4 + S5_DYN_POOL default ${DATA}, exported (v4 set S5_DYN_SAMPLE=1 without a pool; job 62377277 stopped in the shim: "[s5dyn] ... needs S5_DYN_POOL"). v4 header follows.
# v4 = v3 + default ENTRY split_main_v7 (rollout dump executor). v3 header follows.
# v3 = v2 + agent loops agent_loops_tau2_v4.yaml (tau2_agent_loop_v3: both names stay on the v2 loop). v2 header follows.
# v2 = v1 + defaults ENTRY split_main_v6 (padded adapter sentinel) and ADV grpo_excl_flat, agent loops agent_loops_tau2_v3.yaml,
# ++checkpoint_manager_class. v1 header follows.
# [telecom_boed] grpo_pm_split2n_v1: 2-node Perlmutter SPLIT GRPO communication test (new file; nothing else edited).
# Layout: node A (batch host) = verl trainer pool (FSDP2 actor, 4x A100), node B = vLLM rollout pool (4x A100, TP=1 x 4 replicas), ONE Ray cluster across both
#   (ray start --head on A, worker on B, each as its own `srun --nodes=1 --ntasks=1` step with --block; the driver runs in the batch shell on A after both nodes are in `ray status`).
#   Weights go A -> B through verl's NCCL checkpoint engine, adapter-only (config s5_grpo_split_b, rollout.checkpoint_manager_class lora_ckpt_sync_v3, shim vllm031_v14).
# Based on slurm/grpo_local_split_v5.sh (env, shim, entry, preflight, thread cuts) and slurm/grpo_pm_v11.sbatch (CFS paths, caches). It is a COMMUNICATION test, not training:
#   defaults STEPS=3 BATCH=4 N=4, DATA results/grpo_tasks/s5sel/s5sel_train54.jsonl, S5_DYN_SAMPLE=1, bypass_mode=true, user temperature 0.7.
# NCCL transport: the ddl-verl env has only the pip NCCL (no Slingshot plugin; FC-006). The node script therefore applies the settings of NERSC's module nccl/2.29.2-cu13
#   (read with `module show`): LD_LIBRARY_PATH gets /global/common/software/nersc9/nccl/2.29.2-cu13/{lib,plugin/lib} + libfabric, NCCL_NET="AWS Libfabric", NCCL_SOCKET_IFNAME=hsn,
#   NCCL_CROSS_NIC=2, NCCL_NET_GDR_LEVEL=PHB, FI_CXI_*. Same lib for torch and cupy (the checkpoint-engine master uses cupy). NCCL_TRANSPORT=socket falls back to NET/Socket.
#   Which transport was really used is written to <run>/nccl_transport.txt (grep of the NCCL INIT,NET lines). NCCL_DEBUG=INFO, NCCL_DEBUG_SUBSYS=INIT,NET for the whole run (NCCL cannot toggle per step).
# Knobs (sbatch --export=ALL,K=V,...): CONFIG (s5_grpo_split_b), SHIM (vllm031_v14), ENTRY (telecom_boed.learn.split_main_v4), ADV (grpo_excl), EXCL (1: agent loop tau2_telecom_v2),
#   TAG, STEPS, BATCH, N, TP (1), DATA, ADAPTER, MODEL_DIR, USER_TEMP (0.7), S5_SYNC_DTYPE (""|fp8), S5_SYNC_EVERY (1), S5_DYN_SAMPLE (1), NCCL_TRANSPORT (ofi|socket), NCCL_DEBUG (INFO),
#   RAY_CPUS (48 per node), AGENT_WORKERS (4), RAY_PORT (6390), EXTRA (space-separated hydra overrides, appended last), PKG (code root; default CFS mirror).
# Submit (from the CFS repo root so the relative -o/-e paths resolve):
#   cd /global/cfs/cdirs/m4431/kbmkbm/ddl && sbatch telecom_boed/slurm/grpo_pm_split2n_v1.sbatch
# DRY_RUN=1 bash this-file prints every command (ray start, srun, python) without running anything (set PKG=<local telecom_boed> when not on Perlmutter).
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 2
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH -J grpopmsplit
#SBATCH -o telecom_boed/logs/%x-%j.out
#SBATCH -e telecom_boed/logs/%x-%j.err
set -euo pipefail
DRY="${DRY_RUN:-0}"
CFS=/global/cfs/cdirs/m4431/kbmkbm
export CFS ROOT="${CFS}" PY="${CFS}/envs/ddl-verl/bin/python" PKG="${PKG:-${CFS}/ddl/telecom_boed}"
JOB="${SLURM_JOB_ID:-dry$$}"; export JOB
CONFIG="${CONFIG:-s5_grpo_split_b}"; SHIM="${SHIM:-vllm031_v14}"; ENTRY="${ENTRY:-telecom_boed.learn.split_main_v7}"; ADV="${ADV:-grpo_excl_flat}"
EXCL="${EXCL:-1}"; TAG="${TAG:-split2n_comm_test}"; STEPS="${STEPS:-3}"; BATCH="${BATCH:-4}"; N="${N:-4}"; TP="${TP:-1}"
NTRAIN=4; NROLL=4; USER_TEMP="${USER_TEMP:-0.7}"
DATA="${DATA:-${PKG}/results/grpo_tasks/s5sel/s5sel_train54.jsonl}"
ADAPTER="${ADAPTER:-/pscratch/sd/k/kbmkbm/ddl/telecom_boed/sft/sft_v2_label_e2_d0}"
SC="${SCRATCH:-/pscratch/sd/k/kbmkbm}"
MODEL_DIR="${MODEL_DIR:-$(ls -d "${SC}"/ddl/hf_cache/hub/models--Qwen--Qwen3-8B/snapshots/* 2>/dev/null | head -n 1 || true)}"
[[ -n "${MODEL_DIR}" ]] || { [[ "${DRY_RUN:-0}" == 1 ]] && MODEL_DIR="<MODEL_SNAPSHOT_DIR>" || { echo "[split2n] no Qwen3-8B snapshot under ${SC}/ddl/hf_cache" >&2; exit 2; }; }
RAY_CPUS="${RAY_CPUS:-48}"; AGENT_WORKERS="${AGENT_WORKERS:-4}"; RAY_PORT="${RAY_PORT:-6390}"
NCCL_TRANSPORT="${NCCL_TRANSPORT:-ofi}"; NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
S5_SYNC_DTYPE="${S5_SYNC_DTYPE:-}"; S5_SYNC_EVERY="${S5_SYNC_EVERY:-1}"
S5_DYN_SAMPLE="${S5_DYN_SAMPLE:-1}"; S5_FUSED_TEMP="${S5_FUSED_TEMP:-1}"; S5_DYN_POOL="${S5_DYN_POOL:-${DATA}}"
[[ "${S5_DYN_SAMPLE}" != 1 || -f "${S5_DYN_POOL}" ]] || { echo "[split2n] S5_DYN_POOL ${S5_DYN_POOL} is not a file" >&2; exit 2; }
[[ "${CONFIG}" == *_b ]] || { echo "[split2n] CONFIG ${CONFIG}: this launcher is adapter-only (config *_b)" >&2; exit 2; }
[[ "${EXCL}" =~ ^[01]$ ]] || { echo "EXCL must be 0 or 1" >&2; exit 2; }
[[ "${NCCL_TRANSPORT}" =~ ^(ofi|socket)$ ]] || { echo "NCCL_TRANSPORT must be ofi or socket" >&2; exit 2; }
case "${S5_SYNC_DTYPE}" in ""|bf16|native|off|fp8) ;; *) echo "S5_SYNC_DTYPE=${S5_SYNC_DTYPE}: use fp8 or leave unset" >&2; exit 2;; esac
[[ "${S5_SYNC_EVERY}" =~ ^[1-9][0-9]*$ ]] || { echo "S5_SYNC_EVERY=${S5_SYNC_EVERY}: need an integer >= 1" >&2; exit 2; }
(( (BATCH * N) % NTRAIN == 0 )) || { echo "BATCH*N must be divisible by ${NTRAIN} trainer GPUs" >&2; exit 2; }
(( NROLL % TP == 0 )) || { echo "NROLL ${NROLL} not divisible by TP ${TP}" >&2; exit 2; }
export CONFIG SHIM ENTRY ADV EXCL TAG STEPS BATCH N TP DATA ADAPTER MODEL_DIR RAY_CPUS AGENT_WORKERS RAY_PORT NCCL_TRANSPORT NCCL_DEBUG S5_SYNC_DTYPE S5_SYNC_EVERY S5_DYN_SAMPLE S5_DYN_POOL S5_FUSED_TEMP
export S5_ADAPTER_SYNC=1
source "${PKG}/scripts/s5_preflight_v1.sh"
s5_preflight "${PKG}" "${CONFIG}" "${TAG}" "${SHIM}" "${DATA}" "${BATCH}" python3 "${EXTRA:-}" || exit 2
if [[ "${DRY}" == 1 ]]; then OUT="${TMPDIR:-/tmp}/grpo_pm_split2n_dry/${JOB}"; else OUT="${SC}/ddl/telecom_boed/grpo_pm/${JOB}"; fi
export OUT; mkdir -p "${OUT}"
LOGKEEP="${PKG}/logs/${SLURM_JOB_NAME:-grpopmsplit}-${JOB}"
# ---- command helpers: DRY_RUN prints instead of running --------------------------------------------------------------------------------------
R() { if [[ "${DRY}" == 1 ]]; then printf '+'; printf ' %q' "$@"; printf '\n'; else "$@"; fi; }
RL() { local f="$1"; shift; if [[ "${DRY}" == 1 ]]; then printf '+'; printf ' %q' "$@"; printf ' > %s 2>&1\n' "${f}"; else "$@" > "${f}" 2>&1; fi; }
if [[ "${DRY}" == 1 ]]; then NODES=(nodeA nodeB); else mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}"); fi
(( ${#NODES[@]} == 2 )) || { echo "need exactly 2 nodes, got ${#NODES[@]}" >&2; exit 2; }
HEAD="${NODES[0]}"; WORK="${NODES[1]}"
# ---- per-node script (run on BOTH nodes through srun; sourced with role=env by the driver shell). Written once to the run dir (Lustre), never edited while the job runs. ----
NODE_SH="${OUT}/node_env.sh"
cat > "${NODE_SH}" <<'NODE_EOF'
#!/bin/bash
# usage: bash node_env.sh head|worker   or   source node_env.sh env
set -euo pipefail
ROLE="${1:-env}"
NODE_CACHE="/tmp/kbmkbm_s2n_${JOB}"; export RAY_TMPDIR="/tmp/kbm_r${JOB}"     # short: AF_UNIX path limit 107 bytes
mkdir -p "${NODE_CACHE}"/{home,tmp,xdg,triton,inductor,vllm} "${RAY_TMPDIR}"
export HOME="${NODE_CACHE}/home" TMPDIR="${NODE_CACHE}/tmp" XDG_CACHE_HOME="${NODE_CACHE}/xdg" TRITON_CACHE_DIR="${NODE_CACHE}/triton" \
       TORCHINDUCTOR_CACHE_DIR="${NODE_CACHE}/inductor" VLLM_CACHE_ROOT="${NODE_CACHE}/vllm"      # flock caches stay node-local (FC-011), never CFS/Lustre
SC="${SCRATCH:-/pscratch/sd/k/kbmkbm}"
export HF_HOME="${SC}/ddl/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_CACHE="${HF_HOME}/hub" HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub" TRANSFORMERS_CACHE="${HF_HOME}/hub"
[[ -d "${NODE_CACHE}/tau2_data" ]] || cp -r "${CFS}/ext/tau2-bench/data" "${NODE_CACHE}/tau2_data"
[[ -d "${NODE_CACHE}/pkgsrc" ]] || cp -r "${PKG}/src" "${NODE_CACHE}/pkgsrc"
[[ -d "${NODE_CACHE}/shim" ]] || cp -r "${PKG}/shims/${SHIM}" "${NODE_CACHE}/shim"
export TAU2_DATA_DIR="${NODE_CACHE}/tau2_data"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 DO_NOT_TRACK=1 VLLM_USE_V1=1 RAY_DEDUP_LOGS=0
unset PYTORCH_CUDA_ALLOC_CONF                       # SPLIT_EXPANDABLE=0 as in grpo_local_split_v5.sh
export RAY_enable_worker_prestart=0 RAY_prestart_worker_first_driver=0 RAY_num_server_call_thread=1 RAY_core_worker_num_server_call_thread=1
export PYTHONPATH="${CFS}/envs/cupy_overlay:${NODE_CACHE}/shim:${NODE_CACHE}/pkgsrc:${ROOT}/ext/tau2-bench/src:${ROOT}/envs/ddl-verl-tau2extra:${ROOT}/src/verl-ddl"
# NCCL / Slingshot: NERSC module nccl/2.29.2-cu13 settings applied by hand (no `module` in a non-login step)
if [[ "${NCCL_TRANSPORT}" == ofi ]]; then
  N2=/global/common/software/nersc9/nccl/2.29.2-cu13
  export LD_LIBRARY_PATH="${N2}/lib:${N2}/plugin/lib:/opt/cray/libfabric/2.3.1/lib64:/usr/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  export NCCL_NET="AWS Libfabric" NCCL_SOCKET_IFNAME=hsn NCCL_CROSS_NIC=2 NCCL_NET_GDR_LEVEL=PHB FI_CXI_DISABLE_HOST_REGISTER=1 FI_CXI_RDZV_THRESHOLD=0 FI_PROVIDER=cxi
else
  export NCCL_NET=Socket NCCL_SOCKET_IFNAME=hsn     # pip NCCL, TCP over the hsn interfaces
fi
export NCCL_DEBUG NCCL_DEBUG_SUBSYS=INIT,NET
MYIP="$(ip -o -4 addr show dev hsn0 2>/dev/null | awk '{split($4,a,"/"); print a[1]; exit}' || true)"; MYIP="${MYIP:-$(hostname -i | awk '{print $1}' || true)}"
export MYIP
ulimit -n 65536 2>/dev/null || true
NCPU="${RAY_CPUS}"
case "${ROLE}" in
  head)   echo "[node] head $(hostname) ip=${MYIP} ulimit_u=$(ulimit -u)"
          exec "${ROOT}/envs/ddl-verl/bin/ray" start --head --node-ip-address="${MYIP}" --port="${RAY_PORT}" --num-cpus="${NCPU}" --num-gpus=4 \
               --include-dashboard=false --temp-dir="${RAY_TMPDIR}" --block ;;
  worker) echo "[node] worker $(hostname) ip=${MYIP} head=${HEAD_IP}:${RAY_PORT}"
          exec "${ROOT}/envs/ddl-verl/bin/ray" start --address="${HEAD_IP}:${RAY_PORT}" --node-ip-address="${MYIP}" --num-cpus="${NCPU}" --num-gpus=4 \
               --temp-dir="${RAY_TMPDIR}" --block ;;
  env) : ;;
  collect) mkdir -p "${OUT}/nodelogs"; for f in "${RAY_TMPDIR}"/session_latest/logs/worker-*.{out,err}; do
             [[ -f "$f" ]] && grep -E "NCCL INFO|NET/|Using network|Selected provider|Connected all|cxi|libfabric|OFI" "$f" | head -200 | sed "s#^#$(hostname) $(basename "$f"): #"; done > "${OUT}/nodelogs/nccl_$(hostname).txt" 2>/dev/null || true
           cp "${RAY_TMPDIR}"/session_latest/logs/raylet.out "${OUT}/nodelogs/raylet_$(hostname).out" 2>/dev/null || true
           nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader > "${OUT}/nodelogs/gpu_end_$(hostname).csv" 2>&1 || true ;;
  clean)  rm -rf "${NODE_CACHE}" "${RAY_TMPDIR}" ;;
esac
NODE_EOF
if [[ "${DRY}" == 1 ]]; then echo "# node script written to ${NODE_SH}"; fi
# ---- Ray head IP: high-speed interface hsn0 of node A (this shell runs on A) ------------------------------------------------------------------
HEAD_IP="$(ip -o -4 addr show dev hsn0 2>/dev/null | awk '{split($4,a,"/"); print a[1]; exit}' || true)"; HEAD_IP="${HEAD_IP:-$(hostname -i 2>/dev/null | awk '{print $1}' || true)}"; HEAD_IP="${HEAD_IP:-<HEAD_HSN0_IP>}"
export HEAD_IP
SRUN=(srun --overlap --nodes=1 --ntasks=1 --gpus-per-node=4 --cpus-per-task=128 --export=ALL)
RAY_PIDS=()
finalize() {
  trap - EXIT TERM INT
  set +e
  echo "[split2n] finalize $(date -Is)"
  for nd in "${HEAD}" "${WORK}"; do R "${SRUN[@]}" -w "${nd}" bash "${NODE_SH}" collect; done
  for p in "${RAY_PIDS[@]:-}"; do [[ -n "${p}" ]] && kill "${p}" 2>/dev/null; done
  sleep 5
  for nd in "${HEAD}" "${WORK}"; do R "${SRUN[@]}" -w "${nd}" bash "${NODE_SH}" clean; done
  grep -hE "Using network|NET/OFI|NET/Socket|Selected provider|Initialized NET plugin|NCCL_SOCKET_IFNAME|Using non-device net plugin|Channel [0-9]+/[0-9]+ : .*via NET" "${OUT}/main.log" "${OUT}"/nodelogs/nccl_*.txt 2>/dev/null | sort -u | head -80 > "${OUT}/nccl_transport.txt"
  if grep -q "NET/OFI\|Selected provider\|AWS Libfabric\|Initialized NET plugin Libfabric" "${OUT}/nccl_transport.txt" 2>/dev/null; then TR=OFI; elif grep -q "NET/Socket" "${OUT}/nccl_transport.txt" 2>/dev/null; then TR=Socket; else TR=unknown; fi
  echo "[split2n] nccl transport seen: ${TR} (requested ${NCCL_TRANSPORT}); lines in ${OUT}/nccl_transport.txt" | tee -a "${OUT}/job_info.txt"
  if [[ "${DRY}" != 1 ]]; then
    python3 -I "${PKG}/scripts/s5_comm_report.py" "${OUT}" > /dev/null 2>&1
    python3 -I "${PKG}/scripts/s5_split_check_v2.py" "${OUT}/main.log" adapter "${STEPS}" "${RC:-1}" 2>&1 | tee "${OUT}/passcheck.txt"
    mkdir -p "${LOGKEEP}"
    cp "${OUT}"/{job_info.txt,passcheck.txt,comm_report.md,comm_report.json,nccl_transport.txt} "${LOGKEEP}/" 2>/dev/null
    tail -n 3000 "${OUT}/main.log" > "${LOGKEEP}/main_tail.log" 2>/dev/null
    cp -r "${OUT}/nodelogs" "${LOGKEEP}/" 2>/dev/null
    echo "[split2n] run dir ${OUT}; small logs ${LOGKEEP}"
  fi
}
trap 'exit 143' TERM INT
trap finalize EXIT
# ---- bring up Ray: head on A, worker on B (each its own srun step, --block, backgrounded) ----------------------------------------------------
if [[ "${DRY}" == 1 ]]; then echo "+ source ${NODE_SH} env; ${PY} -c 'import cupy'  (driver env + cupy check)"; else
source "${NODE_SH}" env      # driver shell (on A) gets the same node-local env; also stages the node-local copies on A
if ! "${PY}" -c "import cupy; print('cupy', cupy.__version__)"; then echo "[split2n] cupy missing (overlay ${CFS}/envs/cupy_overlay): the NCCL checkpoint engine cannot load" >&2; exit 2; fi
fi
RL "${OUT}/ray_head.log" "${SRUN[@]}" -w "${HEAD}" bash "${NODE_SH}" head &
RAY_PIDS+=($!)
if [[ "${DRY}" != 1 ]]; then sleep 20; fi
RL "${OUT}/ray_worker.log" "${SRUN[@]}" -w "${WORK}" bash "${NODE_SH}" worker &
RAY_PIDS+=($!)
if [[ "${DRY}" == 1 ]]; then
  echo "+ wait until ray sees 2 alive nodes and 8 GPUs at ${HEAD_IP}:${RAY_PORT} (python ray.nodes() poll, 600 s limit)"
else
  ok=0
  for i in $(seq 1 120); do
    r="$("${PY}" - <<EOF 2>/dev/null || true
import ray
ray.init(address="${HEAD_IP}:${RAY_PORT}", logging_level=40)
n=[x for x in ray.nodes() if x["Alive"]]
print(len(n), int(sum(x["Resources"].get("GPU",0) for x in n)))
EOF
)"
    echo "[split2n] ray poll ${i}: alive_nodes,gpus=${r:-none}"
    if [[ "${r}" == "2 8" ]]; then ok=1; break; fi
    sleep 5
  done
  (( ok )) || { echo "[split2n] ray cluster did not reach 2 nodes / 8 GPUs" >&2; exit 3; }
fi
# ---- hydra overrides (as grpo_local_split_v5.sh; trainer pool = node A, rollout pool = node B) ---------------------------------------------------
ARGS=(--config-path "${PKG}/configs/verl" --config-name "${CONFIG}"
  data.train_files="${DATA}" data.val_files="${DATA}" data.train_batch_size="${BATCH}"
  actor_rollout_ref.model.path="${MODEL_DIR}" actor_rollout_ref.model.lora_adapter_path="${ADAPTER}"
  actor_rollout_ref.actor.ppo_mini_batch_size="${BATCH}" actor_rollout_ref.rollout.n="${N}"
  actor_rollout_ref.rollout.agent.agent_loop_config_path="${PKG}/configs/verl/agent_loops_tau2$([[ "${EXCL}" == 1 ]] && echo _v4).yaml"
  trainer.total_training_steps="${STEPS}" trainer.experiment_name="${TAG}" trainer.default_local_dir="${OUT}/ckpt"
  trainer.rollout_data_dir="${OUT}/rollouts" telecom_s5.episode_dir="${OUT}/episodes" +telecom_s5.user_temperature="${USER_TEMP}"
  trainer.nnodes=1 trainer.n_gpus_per_node="${NTRAIN}" rollout.nnodes=1 rollout.n_gpus_per_node="${NROLL}"
  ray_kwargs.ray_init.num_cpus=null +ray_kwargs.ray_init.address="${HEAD_IP}:${RAY_PORT}"
  actor_rollout_ref.rollout.agent.num_workers="${AGENT_WORKERS}" actor_rollout_ref.rollout.tensor_model_parallel_size="${TP}" actor_rollout_ref.rollout.layered_summon=false
  ++actor_rollout_ref.rollout.checkpoint_manager_class=telecom_boed.learn.lora_ckpt_sync_v3.CheckpointEngineManager
  algorithm.rollout_correction.bypass_mode=true reward.num_workers=1 algorithm.adv_estimator="${ADV}")
if [[ "${EXCL}" == 1 ]]; then ARGS+=(actor_rollout_ref.rollout.agent.default_agent_loop=tau2_telecom_v2); fi
read -r -a _EXTRA <<< "${EXTRA:-}"; ARGS+=("${_EXTRA[@]}")
export S5_MEM_DIR="${OUT}/mem"; mkdir -p "${S5_MEM_DIR}"
export S5_TRACE="${S5_TRACE:-1}" S5_LORA_DEBUG="${S5_LORA_DEBUG:-1}" S5_WD_PERIOD="${S5_WD_PERIOD:-120}"
{
  echo "job=${JOB} nodes=${HEAD},${WORK} head_ip=${HEAD_IP}:${RAY_PORT} config=${CONFIG} shim=${SHIM} entry=${ENTRY} adv=${ADV} excl=${EXCL} tag=${TAG} steps=${STEPS} batch=${BATCH} n=${N} tp=${TP}"
  echo "data=${DATA} adapter=${ADAPTER} model=${MODEL_DIR} user_temp=${USER_TEMP} bypass_mode=true dyn_sample=${S5_DYN_SAMPLE} fused_temp=${S5_FUSED_TEMP}"
  echo "sync_dtype=${S5_SYNC_DTYPE:-native} sync_every=${S5_SYNC_EVERY} nccl_transport_req=${NCCL_TRANSPORT} NCCL_NET=${NCCL_NET:-} NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-} NCCL_NET_GDR_LEVEL=${NCCL_NET_GDR_LEVEL:-} NCCL_CROSS_NIC=${NCCL_CROSS_NIC:-} NCCL_DEBUG=${NCCL_DEBUG}"
  echo "${PY} -m ${ENTRY} ${ARGS[*]}"
  if [[ "${DRY}" != 1 ]]; then
    "${PY}" -c "import importlib.metadata as m, importlib.util as u, sys, torch; print(sys.executable, 'verl at', u.find_spec('verl').origin, *[f'{p} {m.version(p)}' for p in ('torch','vllm','verl','peft','transformers','ray')], 'torch_nccl', torch.cuda.nccl.version())"
    "${PY}" -c "import cupy.cuda.nccl as n; print('cupy_nccl', n.get_version())" || true
    md5sum "${DATA}" "${ADAPTER}/adapter_model.safetensors" "${PKG}/configs/verl/${CONFIG}.yaml" "${PKG}/shims/${SHIM}/sitecustomize.py" "${PKG}/src/telecom_boed/learn/lora_ckpt_sync_v3.py" 2>&1 || true
  fi
} 2>&1 | tee "${OUT}/job_info.txt"
# GPU memory samplers on both nodes (steps die with the job)
for nd in "${HEAD}" "${WORK}"; do
  RL "${OUT}/gpu_${nd}.csv" "${SRUN[@]}" -w "${nd}" nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv,noheader -l 10 &
  RAY_PIDS+=($!)
done
echo "[split2n] start=$(date -Is)"
set +e
RL "${OUT}/main.log" "${PY}" -m "${ENTRY}" "${ARGS[@]}"
RC=$?
set -e
echo "[split2n] end=$(date -Is) rc=${RC}"
exit "${RC}"
