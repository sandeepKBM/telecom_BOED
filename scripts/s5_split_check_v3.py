# [telecom_boed] s5_split_check_v3 = v2 + numpy-scalar unwrap before parsing (v2 crashed on "actor/grad_norm:np.float64(0.59...)").
"""[telecom_boed] Pass checks for a split-trainer GRPO smoke, v2 of s5_split_check.py (that file is unchanged). Needs the [s5ck] lines written by
lora_ckpt_sync_v3 / split_worker_v3 / shim vllm031_v14 (use the v5 launchers).
usage: python3 -I scripts/s5_split_check_v2.py <main.log> <full|adapter> <steps> <rc> [--compare <other main.log>]
Env: S5_SYNC_EVERY=k (default 1) -> pushes only on steps with should_push (step <= 1 or step % k == 0); S5_SYNC_DTYPE=fp8 is read from the log (wire=fp8).
What changed vs v1 (adapter mode):
* lora_changed: the trainer's adapter at a later push differs from its FIRST push (per-tensor [sum|t|, sum t^2], rel tol 1e-7). v1 tested lora_B_abs > 0,
  which is always true when the adapter starts from the SFT adapter.
* adapter_reached_rollout_worker: for each push step the rollout side's per-tensor checksums equal the trainer's, tensor by tensor (same names, rtol 1e-6).
  fp8: rx must equal the trainer's DEQUANTIZED checksums (rtol 1e-5) and lie within the fp8 rounding bound of the exact ones (sum|t| 7%, sum t^2 15%).
* push_schedule: every [s5ck] tx step is a push step for k, and every `[s5sync] skipped step=N` is a non-push step. Push count requirement uses the schedule.
Everything else (rc0, grad_norm, rollout_probs_diff, s5dyn, byte ratio) is as v1. Exit 0 iff no FAIL."""
import json
import os
import re
import sys

NUM = r"([-+0-9.eEnaif]+)"
SYNC_RE = r"\[s5sync\] mode=(\w+) bytes=(\d+) seconds=([0-9.]+) n_tensors=(\d+) lora_B_abs=(\S+) abs_sum=(\S+) step=(\S+)"
CK_RE = re.compile(r"\[s5ck\] side=(tx|rx) step=(\S+) wire=(\w+) n=(\d+) digest=(\w+) total=(\S+) json=(\{.*?\})(?: dqjson=(\{.*?\}))?$", re.M)
TOL_SAME, TOL_DQ, TOL_FP8_ABS, TOL_FP8_SQ, TOL_CHANGED = 1e-6, 1e-5, 0.07, 0.15, 1e-7


def sync_lines(text):
    return [{"mode": m[1], "bytes": int(m[2]), "sec": float(m[3]), "n": int(m[4]), "B": float(m[5]), "abs": float(m[6]), "step": m[7]}
            for m in re.finditer(SYNC_RE, text)]


def unwrap_np(text):
    """verl 0.9.1 prints numpy scalars as np.float64(0.59...); keep the number only."""
    return re.sub(r"np\.(?:float|int)\d*\(([^()]*)\)", r"\1", text)


def metric(text, key):
    return [float(x) for x in re.findall(re.escape(key) + r":" + NUM, text) if x not in ("nan",)]


def should_push(step, k):  # same rule as lora_ckpt_sync_v2.should_push (stdlib copy: this script runs with python3 -I)
    return step is None or k <= 1 or step <= 1 or step % k == 0


def ck_lines(text):
    """-> (tx list, rx dict step->entry); entry = {step, wire, n, cks, dq}. Later duplicates of a step win on rx; tx keeps push order."""
    tx, rx = [], {}
    for m in CK_RE.finditer(text):
        e = {"step": m[2], "wire": m[3], "n": int(m[4]), "cks": json.loads(m[7]), "dq": json.loads(m[8]) if m[8] else None}
        (tx.append(e) if m[1] == "tx" else rx.__setitem__(m[2], e))
    return tx, rx


def _close(a, b, rtol):
    return abs(a - b) <= rtol * max(abs(a), abs(b), 1e-12)


def tensors_differ(a: dict, b: dict, rtol=TOL_CHANGED):
    """names whose checksums differ between two {name: [abs, sq]} maps (names missing on one side count as differing)."""
    return sorted(n for n in set(a) | set(b) if n not in a or n not in b or not all(_close(x, y, rtol) for x, y in zip(a[n], b[n])))


def compare_rx_tx(tx: dict, rx: dict):
    """-> (ok, detail). tx entry vs rx entry of the same step (see module doc for tolerances)."""
    fp8 = tx["wire"] == "fp8"
    ref = tx["dq"] if fp8 and tx["dq"] else tx["cks"]
    if fp8 and not tx["dq"]:
        return False, "fp8 push without dqjson"
    if set(ref) != set(rx["cks"]):
        return False, f"tensor names differ: tx-only={sorted(set(ref) - set(rx['cks']))[:3]} rx-only={sorted(set(rx['cks']) - set(ref))[:3]}"
    tol = TOL_DQ if fp8 else TOL_SAME
    bad = [n for n in ref if not all(_close(a, b, tol) for a, b in zip(ref[n], rx["cks"][n]))]
    if bad:
        n = bad[0]
        return False, f"{len(bad)}/{len(ref)} tensors differ, e.g. {n}: tx={ref[n]} rx={rx['cks'][n]}"
    if fp8:
        far = [n for n in tx["cks"] if not (_close(tx["cks"][n][0], rx["cks"][n][0], TOL_FP8_ABS) and _close(tx["cks"][n][1], rx["cks"][n][1], TOL_FP8_SQ))]
        if far:
            return False, f"{len(far)} tensors further from the exact adapter than the fp8 bound, e.g. {far[0]}"
    return True, f"{len(ref)} tensors match (wire={tx['wire']})"


def main():
    log, mode, steps, rc = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    k = int(os.environ.get("S5_SYNC_EVERY", "1") or 1)
    text = unwrap_np(open(log, errors="replace").read())
    fails = 0

    def rep(name, ok, detail=""):
        nonlocal fails
        fails += (not ok)
        print(f"[passcheck] {name} {'PASS' if ok else 'FAIL'} {detail}")

    rep("rc0", rc == 0, f"rc={rc}")
    sl = [s for s in sync_lines(text) if s["mode"] == mode]
    need = len([s for s in range(1, steps + 1) if should_push(s, k)])
    rep("s5sync_lines", len(sl) >= need, f"n={len(sl)} need>={need} (every={k}) mode={mode} bytes={[s['bytes'] for s in sl]} sec={[s['sec'] for s in sl]} n_tensors={[s['n'] for s in sl]}")
    gn = metric(text, "actor/grad_norm") or metric(text, "grad_norm")
    rep("grad_norm>0", len(gn) >= steps and all(g > 0 for g in gn), f"values={gn}")
    if mode == "adapter":
        tx, rx = ck_lines(text)
        steps_tx = [e["step"] for e in tx]
        skipped = [int(x) for x in re.findall(r"\[s5sync\] skipped step=(\d+)", text)]
        try:
            bad_push = [s for s in steps_tx if not should_push(int(s), k)]
        except ValueError:
            bad_push = ["non-integer step"]
        bad_skip = [s for s in skipped if should_push(s, k)]
        rep("push_schedule", bool(tx) and not bad_push and not bad_skip, f"every={k} tx_steps={steps_tx} skipped={skipped} pushed_on_non_push_step={bad_push} skipped_on_push_step={bad_skip}")
        if len(tx) >= 2:
            diffs = [len(tensors_differ(tx[0]["cks"], e["cks"])) for e in tx[1:]]
            rep("lora_changed", any(diffs), f"tensors differing from the first push (step {tx[0]['step']}): per later push {diffs} of {tx[0]['n']}; total|A|+|B|={[round(sum(v[0] for v in e['cks'].values()), 6) for e in tx]}")
        else:
            rep("lora_changed", False, f"need >= 2 [s5ck] tx pushes, saw {len(tx)} (no [s5ck] lines = launcher/shim older than v5/v14)")
        res = [(e["step"], *compare_rx_tx(e, rx[e["step"]])) if e["step"] in rx else (e["step"], False, "no rx line") for e in tx]
        rep("adapter_reached_rollout_worker", bool(res) and all(r[1] for r in res), "; ".join(f"step {s}: {d}" for s, _, d in res)[:600])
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


if __name__ == "__main__":
    main()
