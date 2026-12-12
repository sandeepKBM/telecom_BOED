"""[telecom_boed] Pass checks for a split-trainer GRPO smoke (slurm/grpo_local_split_v1.sh). Reads main.log of one run.
usage: python3 -I scripts/s5_split_check.py <main.log> <full|adapter> <steps> <rc> [--compare <other main.log>]
Prints `[passcheck] <name> PASS|FAIL <detail>` lines; exit 0 iff no FAIL. With --compare (run B vs run A) also checks the byte ratio.
Rules: rc 0; one `[s5sync]` line per sync (>= steps); grad_norm > 0 each step; weights changed between syncs (adapter: lora_B_abs > 0 after the first
sync; full: abs_sum differs between syncs); adapter reaches vLLM (adapter: `[s5sync-rx]` lora_B_abs equals the trainer's for the same step, and vLLM logged
from_lora_tensors with n_tensors > 0); rollout-vs-trainer log-prob gap (training/rollout_probs_diff_mean) of steps >= 2 within 3x the step-1 value
(one-step lag makes it grow a little; a never-updated rollout would grow steadily); `[s5dyn]` lines present and none "skipped".
Byte ratio B/A <= 1/15 (rank-64 all-linear LoRA on Qwen3-1.7B is ~1/25 of the bf16 model; on 8B ~1/45)."""
import re
import sys

NUM = r"([-+0-9.eEnaif]+)"


def sync_lines(text):
    out = []
    for m in re.finditer(r"\[s5sync\] mode=(\w+) bytes=(\d+) seconds=([0-9.]+) n_tensors=(\d+) lora_B_abs=(\S+) abs_sum=(\S+) step=(\S+)", text):
        out.append({"mode": m[1], "bytes": int(m[2]), "sec": float(m[3]), "n": int(m[4]), "B": float(m[5]), "abs": float(m[6]), "step": m[7]})
    return out


def metric(text, key):
    return [float(x) for x in re.findall(re.escape(key) + r":" + NUM, text) if x not in ("nan",)]


def main():
    log, mode, steps, rc = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    text = open(log, errors="replace").read()
    fails = 0

    def rep(name, ok, detail=""):
        nonlocal fails
        fails += (not ok)
        print(f"[passcheck] {name} {'PASS' if ok else 'FAIL'} {detail}")

    rep("rc0", rc == 0, f"rc={rc}")
    sl = [s for s in sync_lines(text) if s["mode"] == mode]
    rep("s5sync_lines", len(sl) >= steps, f"n={len(sl)} mode={mode} bytes={[s['bytes'] for s in sl]} sec={[s['sec'] for s in sl]} n_tensors={[s['n'] for s in sl]}")
    gn = metric(text, "actor/grad_norm") or metric(text, "grad_norm")
    rep("grad_norm>0", len(gn) >= steps and all(g > 0 for g in gn), f"values={gn}")
    if mode == "adapter":
        rep("lora_changed", any(s["B"] > 0 for s in sl[1:]), f"lora_B_abs={[s['B'] for s in sl]}")
        rx = {m[3]: float(m[2]) for m in re.finditer(r"\[s5sync-rx\] mode=adapter n_tensors=(\d+) bytes=(\d+) lora_B_abs=(\S+) step=(\S+)", text) for m in [(0, m[1], m[3], m[4])]}
        tx = {s["step"]: s["B"] for s in sl}
        same = bool(rx) and all(k in tx and abs(tx[k] - v) <= 1e-3 * max(1.0, abs(v)) for k, v in rx.items())
        rep("adapter_reached_rollout_worker", same and len(rx) >= steps, f"rx={rx} tx={tx}")
        ft = [int(n) for n in re.findall(r"from_lora_tensors n_tensors=(\d+)", text)]
        rep("vllm_loaded_lora", bool(ft) and max(ft) > 0, f"n_tensors per add_lora={ft[:6]}")
    else:
        rep("weights_changed", len({s["abs"] for s in sl}) > 1, f"abs_sum={[s['abs'] for s in sl]}")
    d = metric(text, "training/rollout_probs_diff_mean")
    ok = len(d) >= 2 and all(x <= 3 * max(d[0], 1e-4) for x in d[1:])
    rep("rollout_probs_diff", ok, f"per_step={d}")
    dyn = re.findall(r"\[s5dyn\][^\n]*", text)
    rep("s5dyn", bool(dyn) and not any("skipped" in x for x in dyn), f"n={len(dyn)} last={dyn[-1][:160] if dyn else ''}")
    if "--compare" in sys.argv:
        other = sync_lines(open(sys.argv[sys.argv.index("--compare") + 1], errors="replace").read())
        a = [s["bytes"] for s in other if s["mode"] == "full"]
        b = [s["bytes"] for s in sl]
        rep("bytes_ratio_B_over_A<=1/15", bool(a and b) and max(b) * 15 <= min(a), f"A={a[:3]} B={b[:3]} ratio={(max(b) / min(a)) if a and b else 'n/a'}")
    sys.exit(1 if fails else 0)


main()
