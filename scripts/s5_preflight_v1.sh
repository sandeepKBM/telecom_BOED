#!/bin/bash
# [telecom_boed] s5_preflight_v1: shared launcher preflight for slurm/grpo_pm_v11.sbatch and slurm/grpo_local_split_v5.sh. Source it, then:
#   s5_preflight <PKG> <CONFIG> <TAG> <SHIM> <DATA> <BATCH> <PY> "<EXTRA overrides>"      (returns 0 = ok; prints `[preflight] REFUSE: ...` and returns 2 otherwise)
# Refuses: (1) fused kernels (config use_fused_kernels: true, unless EXTRA sets it false) without S5_FUSED_TEMP=1 (verl asserts on the per-sample temperature tensor);
#   (2) fused kernels / fsdp2 with a shim that lacks the DTensor gather (marker `_s5_dtensor`, shims v9+); verl's default strategy `fsdp` is treated as FSDP2 unless EXTRA/config says megatron;
#   (3) DATA rows < BATCH (drop_last gives zero batches); (4) CONFIG s5_grpo_split_a with a training-run TAG (A is a sync-bytes baseline only: its customer
#   simulator is the policy; allowed tags start with local_smoke or sync_baseline); (5) missing config / shim / data file.
s5_preflight() {
  local PKG="$1" CONFIG="$2" TAG="$3" SHIM="$4" DATA="$5" BATCH="$6" PY="${7:-python3}" EXTRA="${8:-}"
  local cfg="${PKG}/configs/verl/${CONFIG}.yaml" shimf="${PKG}/shims/${SHIM}/sitecustomize.py" fused=0 rows
  _refuse() { echo "[preflight] REFUSE: $*" >&2; return 2; }
  [[ -f "${cfg}" ]] || { _refuse "config ${cfg} not found"; return 2; }
  [[ -f "${shimf}" ]] || { _refuse "shim ${shimf} not found"; return 2; }
  [[ -f "${DATA}" ]] || { _refuse "DATA ${DATA} not found"; return 2; }
  if grep -Eq '^[[:space:]]*use_fused_kernels:[[:space:]]*true' "${cfg}"; then fused=1; fi
  [[ "${EXTRA}" == *use_fused_kernels=false* ]] && fused=0
  [[ "${EXTRA}" == *use_fused_kernels=true* ]] && fused=1
  if (( fused )) && [[ "${S5_FUSED_TEMP:-}" != "1" ]]; then
    _refuse "config ${CONFIG} uses fused kernels but S5_FUSED_TEMP=${S5_FUSED_TEMP:-<unset>} (need 1: verl asserts on the per-sample temperature tensor)"; return 2
  fi
  if (( fused )) && [[ "${EXTRA}" != *megatron* ]] && ! grep -q '_s5_dtensor' "${shimf}"; then
    _refuse "shim ${SHIM} has no DTensor gather for the fused path (needs shim v9+, marker _s5_dtensor): FSDP2 + fused kernels fails with it"; return 2
  fi
  if [[ "${EXTRA}" == *fsdp2* ]] && ! grep -q '_s5_dtensor' "${shimf}"; then
    _refuse "EXTRA selects fsdp2 but shim ${SHIM} has no DTensor gather"; return 2
  fi
  case "${DATA}" in
    *.parquet) rows=$("${PY}" -c "import pyarrow.parquet as q,sys; print(q.ParquetFile(sys.argv[1]).metadata.num_rows)" "${DATA}" 2>/dev/null || echo -1) ;;
    *) rows=$(grep -c '[^[:space:]]' "${DATA}") ;;
  esac
  if [[ "${rows}" == -1 ]]; then echo "[preflight] WARN: cannot count rows of ${DATA} (pyarrow missing?)" >&2
  elif (( rows < BATCH )); then _refuse "DATA has ${rows} rows < BATCH ${BATCH} (drop_last leaves zero batches): ${DATA}"; return 2; fi
  if [[ "${CONFIG}" == "s5_grpo_split_a" && "${TAG}" != local_smoke* && "${TAG}" != sync_baseline* ]]; then
    _refuse "config s5_grpo_split_a is a sync-bytes baseline only (customer simulator = the policy); TAG=${TAG} looks like a training run (allowed: local_smoke*, sync_baseline*)"; return 2
  fi
  echo "[preflight] ok config=${CONFIG} tag=${TAG} shim=${SHIM} fused=${fused} fused_temp=${S5_FUSED_TEMP:-} rows=${rows} batch=${BATCH}" >&2
  return 0
}
