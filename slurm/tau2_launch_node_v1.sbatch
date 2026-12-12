#!/bin/bash
# [telecom_boed] full-node data runs v1 (S6, 2026-11-26): ONE Perlmutter GPU node, 4 workers (slurm/tau2_node_worker_v1.sh), one
# vLLM server per A100. Worker i runs shard i of every config stem: <stem>_s<i>of<NGPU> (learn/splits.shard_ids), in STEMS order.
# More nodes = more jobs (one node each; split the stems or use a larger shard count).
# Submit from the CFS mirror root (/global/cfs/cdirs/m4431/kbmkbm/ddl):
#   sbatch --export=ALL,RUN_TAG=s6a,STEMS="s6a_teacher_t07x4" telecom_boed/slurm/tau2_launch_node_v1.sbatch
#   smoke: sbatch -q debug -t 00:30:00 --export=ALL,RUN_TAG=s6smk,STEMS="<smoke stem>" telecom_boed/slurm/tau2_launch_node_v1.sbatch
# Knobs: STEMS (required), NGPU (4), RUN_TAG, TAU2_TIMEOUT_S (per config, default 900 as in v3), DRY_RUN=1, and every
# tau2_node_worker_v1.sh / v3 knob (passed through the environment).
# Outputs: $SCRATCH/ddl/telecom_boed/runs/<RUN_TAG>_<job>/w<i>/<config>/ (results.json, sidecar.jsonl, events.jsonl, ...), w<i>.log.
# The worker script is copied to node-local /tmp first and run from there (a script on a network FS edited mid-run dies with
# "Stale file handle").
#SBATCH -A m4431_g
#SBATCH -C gpu&hbm40g
#SBATCH -q regular
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 128
#SBATCH --gpus-per-node=4
#SBATCH -J tel_node
#SBATCH --exclude=nid003768
#SBATCH -o telecom_boed/logs/%x-%j.out
#SBATCH -e telecom_boed/logs/%x-%j.err
set -euo pipefail
: "${STEMS:?set STEMS (space-separated config stems; worker i runs <stem>_s<i>of<NGPU>)}"
NG="${NGPU:-4}"
PKG=/global/cfs/cdirs/m4431/kbmkbm/ddl/telecom_boed
JOB="${SLURM_JOB_ID:-dry}"
OUT="${SCRATCH:-/tmp}/ddl/telecom_boed/runs/${RUN_TAG:-node}_${JOB}"

worker_configs() {  # worker_configs I -> "<stem>_s<I>of<NG> ..."
  local i=$1 s out=""
  for s in ${STEMS}; do out+="${s}_s${i}of${NG} "; done
  echo "${out% }"
}

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  for i in $(seq 0 $((NG - 1))); do echo "DRY_RUN tau2_launch_node_v1 w${i}: CUDA_VISIBLE_DEVICES=${i} CONFIGS='$(worker_configs "${i}")'"; done
  exit 0
fi

SNAP="/tmp/kbmkbm_node_${JOB}"; mkdir -p "${SNAP}" "${OUT}"
cp "${PKG}/slurm/tau2_node_worker_v1.sh" "${SNAP}/worker.sh"
{ echo "job=${JOB} node=$(hostname) ngpu=${NG} stems=${STEMS} run_tag=${RUN_TAG:-node}"; nvidia-smi -L; } | tee "${OUT}/node_info.txt"

pids=()
for i in $(seq 0 $((NG - 1))); do
  CUDA_VISIBLE_DEVICES="${i}" WORKER_ID="${i}" CONFIGS="$(worker_configs "${i}")" RUN_TAG="${RUN_TAG:-node}" \
    bash "${SNAP}/worker.sh" > "${OUT}/w${i}.log" 2>&1 &
  pids+=($!)
done
worst=0
for i in $(seq 0 $((NG - 1))); do
  rc=0; wait "${pids[$i]}" || rc=$?
  echo "worker=${i} rc=${rc}" | tee -a "${OUT}/node_info.txt"
  [[ ${rc} -gt ${worst} ]] && worst=${rc}
done
echo "node_done worst_rc=${worst} wall_s=${SECONDS}" | tee -a "${OUT}/node_info.txt"
exit "${worst}"
