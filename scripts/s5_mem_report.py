#!/usr/bin/env python3
"""[telecom_boed] S5 GPU memory report (machine-written). Reads a GRPO smoke dir (KEEP of slurm/grpo_local_smoke_v5.sh, or a Perlmutter
mirror dir): `[s5mem]` lines from main.log / *.out / *.err (shim vllm031_v6 S5_MEM_LOG=1), the nvidia-smi sampler csv (gpu.csv or
gpu_mem_*.csv) and s5mem_snapshot_rank*.json (S5_MEM_SNAPSHOT=1). Prints markdown to stdout.
Usage: s5_mem_report.py DIR"""
import glob
import json
import os
import re
import sys

LINE = re.compile(r"\[s5mem\] rank=(\d+) phase=(\S+) max_alloc_gb=([\d.]+) max_reserved_gb=([\d.]+)(?: err=(.*))?")


def main() -> int:
    d = sys.argv[1]
    logs = [p for pat in ("main.log", "*.out", "*.err") for p in glob.glob(os.path.join(d, pat))]
    rows = []
    for p in logs:
        with open(p, errors="replace") as fh:
            for ln in fh:
                m = LINE.search(ln)
                if m:
                    rows.append((int(m[1]), m[2], float(m[3]), float(m[4]), (m[5] or "").strip()))
    print(f"# GPU memory report: {d}\n\n(machine-written by scripts/s5_mem_report.py)\n")
    if rows:
        print("## Per phase (torch allocator, per rank; `_pre` = peak since the previous phase: weight sync, idle)\n")
        print("| # | rank | phase | max allocated GB | max reserved GB | error |\n|---|---|---|---|---|---|")
        for i, r in enumerate(rows):
            print(f"| {i} | {r[0]} | {r[1]} | {r[2]:.2f} | {r[3]:.2f} | {r[4] if r[4] not in ('', 'None') else ''} |")
        print()
        peak = {}
        for r in rows:
            peak[r[1]] = max(peak.get(r[1], 0.0), r[2])
        print("Peak allocated by phase (all ranks): " + ", ".join(f"{k} {v:.2f} GB" for k, v in sorted(peak.items())) + "\n")
    else:
        print("No `[s5mem]` lines (S5_MEM_LOG not set, or the run ended before the first actor phase).\n")
    for g in sorted(glob.glob(os.path.join(d, "gpu.csv")) + glob.glob(os.path.join(d, "gpu_mem_*.csv"))):
        mx = {}
        with open(g) as fh:
            for ln in fh:
                f = [x.strip() for x in ln.split(",")]
                if len(f) >= 3 and f[2].split()[0].isdigit():
                    mx[f[1]] = max(mx.get(f[1], 0), int(f[2].split()[0]))
        if mx:
            print(f"nvidia-smi peak ({os.path.basename(g)}, 10 s samples; includes vLLM and CUDA contexts): "
                  + ", ".join(f"gpu{k} {v / 1024:.1f} GB" for k, v in sorted(mx.items())) + "\n")
    for s in sorted(glob.glob(os.path.join(d, "s5mem_snapshot_rank*.json"))):
        j = json.load(open(s))
        print(f"## Live blocks at the end of the first train phase, rank {j.get('rank')} (err={j.get('err')}): top {len(j.get('top', []))} = "
              f"{j.get('live_gb')} GB\n\n| GB | blocks | where (innermost python frames) |\n|---|---|---|")
        for gb, n, where in j.get("top", []):
            print(f"| {gb:.3f} | {n} | `{where[:160]}` |")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
