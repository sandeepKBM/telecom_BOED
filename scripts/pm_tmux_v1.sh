#!/bin/bash
# [telecom_boed] Perlmutter job ops in named tmux sessions on this host (same split as the ilabu jobs/keep/watch sessions):
#   pmwatch: cdx-agent --watch on the Perlmutter job(s) -> .cdx/watch/pm/status.md + status.jsonl (ssh failures retried)
#   pmjobs : every 120 s, rsync the job's logs/*-<ID>.{out,err} and gpu_mem csv into results/pm_mirror/<ID>/ (local copy)
#   pmkeep : every 10 min, log the NERSC sshproxy cert expiry; warns under 2 h left (renew: sshproxy -u kbmkbm)
# Usage: pm_tmux_v1.sh start JOBID:NAME[,JOBID:NAME...] [OUTTAG]   |   pm_tmux_v1.sh stop   |   pm_tmux_v1.sh status
set -euo pipefail
PKG=/common/users/ss5772/ddl/telecom_boed
W="${PKG}/.cdx/watch/pm"; MIR="${PKG}/results/pm_mirror"; mkdir -p "${W}" "${MIR}"
PM=perlmutter.nersc.gov; CFSLOG=/global/cfs/cdirs/m4431/kbmkbm/ddl/telecom_boed/logs; GRPO=/pscratch/sd/k/kbmkbm/ddl/telecom_boed/grpo
case "${1:-status}" in
start)
  JOBS="${2:?JOBID:NAME[,...]}"; TAG="${3:-}"
  JARGS=""; IDS=""; for j in ${JOBS//,/ }; do JARGS+=" --job ${j}"; IDS+=" ${j%%:*}"; done
  tmux has-session -t pmwatch 2>/dev/null || tmux new -d -s pmwatch \
    "cdx-agent --watch ${JARGS} --slurm-host ${PM} --out-dir ${W} --interval 120 --max-hours 24 --keep-going 2>&1 | tee -a ${W}/watch.log"
  tmux has-session -t pmjobs 2>/dev/null || tmux new -d -s pmjobs "while true; do for id in ${IDS}; do mkdir -p ${MIR}/\$id; \
    rsync -q -e 'ssh -o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR' '${PM}:${CFSLOG}/*-'\$id'.*' ${MIR}/\$id/ 2>/dev/null || echo \"\$(date -Is) rsync logs \$id failed\"; \
    [ -n '${TAG}' ] && rsync -q -e 'ssh -o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR' '${PM}:${GRPO}/${TAG}/gpu_mem_'\$id'.csv' ${MIR}/\$id/ 2>/dev/null; done; sleep 120; done 2>&1 | tee -a ${W}/pmjobs.log"
  tmux has-session -t pmkeep 2>/dev/null || tmux new -d -s pmkeep "while true; do e=\$(ssh-keygen -L -f ~/.ssh/nersc-cert.pub | sed -n 's/.* to //p' | head -1); \
    left=\$(( (\$(date -d \"\$e\" +%s) - \$(date +%s)) / 60 )); msg=\"\$(date -Is) nersc cert expires \$e (\${left} min left)\"; \
    (( left < 120 )) && msg=\"\$msg WARN renew: sshproxy -u kbmkbm\"; echo \"\$msg\" | tee ${W}/keep_last.txt; sleep 600; done 2>&1 | tee -a ${W}/pmkeep.log"
  tmux ls ;;
stop) for s in pmwatch pmjobs pmkeep; do tmux kill-session -t "$s" 2>/dev/null || true; done ;;
status) tmux ls 2>/dev/null | grep -E "^pm(watch|jobs|keep):" || echo "no pm sessions"; cat "${W}/keep_last.txt" 2>/dev/null; tail -5 "${W}/status.md" 2>/dev/null || true ;;
esac
