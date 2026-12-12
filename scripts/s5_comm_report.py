#!/usr/bin/env python3
"""[telecom_boed] S5 split-GRPO communication report (machine-written, stdlib only). Reads each run dir's main.log and writes
<run>/comm_report.md and comm_report.json: per step, the weight push (mode, bytes, seconds, tensor count, effective GB/s, optional fp8 fields)
and the step-time split from verl's `timing_s/*` metrics. Missing data is "-", never invented. With two or more dirs it also writes a
comparison (first dir with a `full` push = A, first with an `adapter` push = B; else given order): bytes ratio B/A and seconds ratio B/A.
Sources in main.log: `[s5sync] mode= bytes= seconds= n_tensors= ... step=N [wire= bytes_native= fp8_max_abs_err=]` (trainer), `[s5sync-rx]` (rollout),
`[s5sync-mgr] total_seconds= step=` (whole manager call incl. group build), `[s5sync] skipped step=N` (S5_SYNC_EVERY), and verl's console metric line
`step:N - key:val - ...` with timing_s/{gen,generate_async,update_actor,update_weights,sync_rollout_weights,step}.
Timing meaning (verl one_step_off_policy): gen = trainer WAITING for the batch generated during the previous step; generate_async = rollout's own
generation time for that batch; update_weights is inside sync_rollout_weights, both inside step. GB/s = bytes / 1e9 / seconds.
Usage: s5_comm_report.py RUN_DIR [RUN_DIR ...] [--compare-out PREFIX]   (PREFIX.md/.json; default <last dir>/comm_compare)"""
import json
import os
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
RAYPFX = re.compile(r"^\([^)]*\)\s*")
KV = re.compile(r"(\w+)=(\S+)")
METRIC = re.compile(r"(?:^|\s)step:(\d+) - (.*)$")
TIMING_KEYS = ["gen", "generate_async", "update_actor", "update_weights", "sync_rollout_weights", "step"]


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_log(path):
    sync, rx, mgr, skipped, timing = {}, {}, {}, set(), {}
    with open(path, errors="replace") as fh:
        for raw in fh:
            ln = RAYPFX.sub("", ANSI.sub("", raw.rstrip("\n")))
            if "[s5sync-rx]" in ln:
                d = dict(KV.findall(ln.split("[s5sync-rx]", 1)[1]))
                if "step" in d:
                    rx[d["step"]] = d
            elif "[s5sync-mgr]" in ln:
                d = dict(KV.findall(ln.split("[s5sync-mgr]", 1)[1]))
                if "step" in d:
                    mgr[d["step"]] = d
            elif "[s5sync] skipped" in ln:
                d = dict(KV.findall(ln.split("[s5sync]", 1)[1]))
                if "step" in d:
                    skipped.add(d["step"])
            elif "[s5sync] mode=" in ln:
                d = dict(KV.findall(ln.split("[s5sync]", 1)[1]))
                if "step" in d:
                    sync[d["step"]] = d
            else:
                m = METRIC.search(ln)
                if m and "timing_s/" in m[2]:
                    t = {}
                    for part in m[2].split(" - "):
                        k, _, v = part.partition(":")
                        if k.startswith("timing_s/") and _num(v) is not None:
                            t[k[len("timing_s/"):]] = float(v)
                    timing[m[1]] = t
    return sync, rx, mgr, skipped, timing


def _stepkey(s):
    n = _num(s)
    return (0, n) if n is not None else (1, 0)


def build(run_dir):
    log = os.path.join(run_dir, "main.log")
    sync, rx, mgr, skipped, timing = parse_log(log)
    steps = sorted(set(sync) | set(rx) | set(mgr) | skipped | set(timing), key=_stepkey)
    rows = []
    for s in steps:
        tx, t = sync.get(s), timing.get(s, {})
        r = {"step": s, "pushed": (None if s not in sync and s not in skipped else s in sync), "skipped": s in skipped}
        if tx:
            b, sec = _num(tx.get("bytes")), _num(tx.get("seconds"))
            r.update(mode=tx.get("mode"), bytes=b, seconds=sec, n_tensors=_num(tx.get("n_tensors")),
                     gbps=(b / 1e9 / sec if b is not None and sec else None), wire=tx.get("wire"),
                     bytes_native=_num(tx.get("bytes_native")), fp8_max_abs_err=_num(tx.get("fp8_max_abs_err")))
        if s in rx:
            r["rx_bytes"] = _num(rx[s].get("bytes"))
        if s in mgr:
            r["mgr_seconds"] = _num(mgr[s].get("total_seconds"))
            if r.get("bytes") and r["mgr_seconds"]:
                r["mgr_gbps"] = r["bytes"] / 1e9 / r["mgr_seconds"]
        for k in TIMING_KEYS:
            if k in t:
                r["t_" + k] = t[k]
        if "update_weights" in t and t.get("step"):
            r["push_frac_of_step"] = t["update_weights"] / t["step"]
        rows.append(r)
    pushes = [r for r in rows if r.get("bytes") is not None]
    modes = sorted({r["mode"] for r in pushes if r.get("mode")})
    tot = {"n_pushes": len(pushes), "n_skipped": len(skipped),
           "bytes": sum(r["bytes"] for r in pushes) if pushes else None,
           "seconds": sum(r["seconds"] for r in pushes if r.get("seconds") is not None) if pushes else None}
    return {"run_dir": run_dir, "log_found": os.path.exists(log), "modes": modes, "rows": rows, "totals": tot}


def f(x, spec=".3f"):
    return "-" if x is None else format(x, spec)


def fb(x):
    return "-" if x is None else f"{int(x):,}"


def render(rep):
    out = [f"# Communication report: {rep['run_dir']}\n", "(machine-written by scripts/s5_comm_report.py; `-` = not logged)\n"]
    if not rep["rows"]:
        out.append("No `[s5sync]` or `timing_s/` lines in main.log (run ended before the first sync, or log missing).\n")
        return "\n".join(out)
    out.append("## Weight push, link trainer -> rollout (NCCL checkpoint engine)\n")
    out.append("| step | pushed | mode | wire | bytes | bytes if bf16 | tensors | push s | GB/s | manager s (incl. group build) | GB/s (manager) | rx bytes | fp8 max abs err |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rep["rows"]:
        if r["pushed"] is None:
            continue
        out.append(f"| {r['step']} | {'skipped' if r['skipped'] else 'yes'} | {r.get('mode') or '-'} | {r.get('wire') or '-'} | {fb(r.get('bytes'))} | "
                   f"{fb(r.get('bytes_native'))} | {f(r.get('n_tensors'), '.0f')} | {f(r.get('seconds'))} | {f(r.get('gbps'), '.4f')} | "
                   f"{f(r.get('mgr_seconds'))} | {f(r.get('mgr_gbps'), '.4f')} | {fb(r.get('rx_bytes'))} | {f(r.get('fp8_max_abs_err'), '.4g')} |")
    out.append("\n## Step-time split (seconds, verl `timing_s/*`)\n")
    out.append("| step | step total | gen (trainer waits for rollout) | generate_async (rollout busy) | update_actor | sync_rollout_weights | update_weights | update_weights / step |")
    out.append("|---|---|---|---|---|---|---|---|")
    for r in rep["rows"]:
        if not any(k.startswith("t_") for k in r):
            continue
        out.append(f"| {r['step']} | {f(r.get('t_step'))} | {f(r.get('t_gen'))} | {f(r.get('t_generate_async'))} | {f(r.get('t_update_actor'))} | "
                   f"{f(r.get('t_sync_rollout_weights'))} | {f(r.get('t_update_weights'))} | {f(r.get('push_frac_of_step'), '.1%')} |")
    t = rep["totals"]
    out.append(f"\nTotals: pushes {t['n_pushes']}, skipped {t['n_skipped']}, bytes {fb(t['bytes'])}, push seconds {f(t['seconds'])}.\n")
    return "\n".join(out)


def compare(reps):
    def mode_of(r, m):
        return m in r["modes"]
    A = next((r for r in reps if mode_of(r, "full")), reps[0])
    B = next((r for r in reps if mode_of(r, "adapter") and r is not A), [r for r in reps if r is not A][0])
    ra = {r["step"]: r for r in A["rows"] if r.get("bytes") is not None}
    rb = {r["step"]: r for r in B["rows"] if r.get("bytes") is not None}
    rows = []
    for s in sorted(set(ra) & set(rb), key=_stepkey):
        a, b = ra[s], rb[s]
        rows.append({"step": s, "bytes_A": a["bytes"], "bytes_B": b["bytes"], "bytes_ratio_B_over_A": b["bytes"] / a["bytes"] if a["bytes"] else None,
                     "sec_A": a.get("seconds"), "sec_B": b.get("seconds"),
                     "sec_ratio_B_over_A": (b["seconds"] / a["seconds"] if a.get("seconds") and b.get("seconds") is not None else None)})
    ta, tb = A["totals"], B["totals"]
    total = {"bytes_ratio_B_over_A": (tb["bytes"] / ta["bytes"] if ta["bytes"] and tb["bytes"] is not None else None),
             "sec_ratio_B_over_A": (tb["seconds"] / ta["seconds"] if ta["seconds"] and tb["seconds"] is not None else None),
             "note": "totals over all pushes of each run (may cover different step sets)"}
    return {"A": A["run_dir"], "B": B["run_dir"], "rows": rows, "total": total}


def render_compare(c):
    out = [f"# Push comparison B/A\n\nA = {c['A']}\nB = {c['B']}\n\n(machine-written by scripts/s5_comm_report.py)\n",
           "| step | bytes A | bytes B | bytes B/A | push s A | push s B | seconds B/A |", "|---|---|---|---|---|---|---|"]
    for r in c["rows"]:
        out.append(f"| {r['step']} | {fb(r['bytes_A'])} | {fb(r['bytes_B'])} | {f(r['bytes_ratio_B_over_A'], '.4f')} | {f(r['sec_A'])} | {f(r['sec_B'])} | "
                   f"{f(r['sec_ratio_B_over_A'], '.3f')} |")
    t = c["total"]
    out.append(f"| all pushes | - | - | {f(t['bytes_ratio_B_over_A'], '.4f')} | - | - | {f(t['sec_ratio_B_over_A'], '.3f')} |\n")
    return "\n".join(out)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    prefix = None
    if "--compare-out" in argv:
        i = argv.index("--compare-out")
        prefix = argv[i + 1]
        del argv[i:i + 2]
    if not argv:
        print(__doc__)
        return 2
    reps = []
    for d in argv:
        rep = build(d)
        reps.append(rep)
        if os.path.isdir(d):
            with open(os.path.join(d, "comm_report.md"), "w") as fh:
                fh.write(render(rep))
            with open(os.path.join(d, "comm_report.json"), "w") as fh:
                json.dump(rep, fh, indent=1)
        print(render(rep))
    if len(reps) >= 2:
        c = compare(reps)
        prefix = prefix or os.path.join(argv[-1], "comm_compare")
        with open(prefix + ".md", "w") as fh:
            fh.write(render_compare(c))
        with open(prefix + ".json", "w") as fh:
            json.dump(c, fh, indent=1)
        print(render_compare(c))
    return 0


if __name__ == "__main__":
    sys.exit(main())
