#!/bin/bash
# v9: runs grpo_local_split_v9.sh. v8 header follows.
# v8: runs grpo_local_split_v8.sh. v7 header follows.
# v7: runs grpo_local_split_v7.sh. v6 header follows.
# v6: runs grpo_local_split_v6.sh (default estimator grpo_excl_flat). v5 header follows.
# v5: runs grpo_local_split_v6.sh (preflight, checksum pass checks v2). A uses TAG local_smoke_split_a (allowed baseline tag).
# v4: runs slurm/grpo_local_split_v6.sh (S5_SYNC_DTYPE / S5_SYNC_EVERY pass through the environment; both default off) and adds the cross-run comm table
#   (scripts/s5_comm_report.py A B -> <B>/comm_compare.md). Same checks as ab_v3 otherwise.
# [telecom_boed] Runs the two split smokes one after the other in ONE job on one 2-GPU node: config A (merged sync) then config B (adapter-only
# sync), each through slurm/grpo_local_split_v6.sh, then the cross-run byte-ratio check. Env knobs pass through (STEPS, BATCH, N, CUPY_DIR, DATA ...).
# Exit code: 0 only if both runs and all pass checks are clean. Run A and B logs: results/grpo_local/local_smoke_split_{a,b}_<stamp>/main.log.
PKG=/common/users/ss5772/ddl/telecom_boed
set -uo pipefail
export STEPS="${STEPS:-3}" BATCH="${BATCH:-4}" N="${N:-4}"
CONFIG=s5_grpo_split_a TAG=local_smoke_split_a bash "${PKG}/slurm/grpo_local_split_v9.sh"; rcA=$?
CONFIG=s5_grpo_split_b TAG=local_smoke_split_b bash "${PKG}/slurm/grpo_local_split_v9.sh"; rcB=$?
A=$(ls -dt "${PKG}"/results/grpo_local/local_smoke_split_a_* 2>/dev/null | head -1); B=$(ls -dt "${PKG}"/results/grpo_local/local_smoke_split_b_* 2>/dev/null | head -1)
echo "[split-ab] rcA=${rcA} rcB=${rcB} A=${A} B=${B}"
python3 -I "${PKG}/scripts/s5_split_check_v2.py" "${B}/main.log" adapter "${STEPS}" "${rcB}" --compare "${A}/main.log" | tee "${B}/passcheck_compare.txt"; rcC=${PIPESTATUS[0]}
echo "[split-ab] compare_rc=${rcC}"
python3 -I "${PKG}/scripts/s5_comm_report.py" "${A}" "${B}" --compare-out "${B}/comm_compare" > /dev/null 2>&1 || true
exit $(( rcA || rcB || rcC ))
