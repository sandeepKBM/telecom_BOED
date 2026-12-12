#!/usr/bin/env python3
"""[telecom_boed] s7 TP bench: build a fixed replay request list from a finished tau2 run's results.json (CPU only).
Each agent/user message with recorded usage becomes one request: model (sftv2l for agent turns, Qwen/Qwen3-8B for user-sim turns),
messages = the history that side saw, max_tokens = recorded completion_tokens (client sets ignore_eos, temperature 0).
Tool schemas and the user-sim's tool list are NOT recorded, so a per-role filler (constant text appended to the system prompt) pads
the prompt to the recorded prompt_tokens (token count estimated with the Qwen3 tokenizer.json, plain ChatML, no tools). Prefix
sharing across turns/episodes is kept (filler is the same text for every episode of a role).
Usage: python s7_tp_bench_build.py --results RESULTS_JSON_OR_RUN_DIR --tokenizer TOKENIZER_JSON --out requests.jsonl [--summary s.json]
"""
import argparse, glob, json, os, statistics, sys
from tokenizers import Tokenizer

AGENT, USER = "sftv2l", "Qwen/Qwen3-8B"

def find_results(p):
    if os.path.isfile(p): return p
    c = glob.glob(os.path.join(p, "simulations", "*", "results.json")) or glob.glob(os.path.join(p, "results.json"))
    if not c: sys.exit(f"no results.json under {p}")
    return c[0]

def tc_oai(tcs):
    return [{"id": t["id"], "type": "function", "function": {"name": t["name"], "arguments": json.dumps(t["arguments"])}} for t in tcs]

def views(msgs, upto):
    """history before msgs[upto], as (agent_view, user_view) message lists."""
    av, uv = [], []
    for m in msgs[:upto]:
        r, tcs, c = m["role"], m.get("tool_calls"), m.get("content")
        if r == "assistant":
            e = {"role": "assistant", "content": c or ""}
            if tcs: e["tool_calls"] = tc_oai(tcs)
            av.append(e)
            if not tcs: uv.append({"role": "user", "content": c or ""})   # user sim sees only agent text
        elif r == "user":
            if tcs:
                uv.append({"role": "assistant", "content": c or "", "tool_calls": tc_oai(tcs)})
            else:
                av.append({"role": "user", "content": c or ""}); uv.append({"role": "assistant", "content": c or ""})
        elif r == "tool":
            e = {"role": "tool", "tool_call_id": m["id"], "content": c or ""}
            (av if m.get("requestor") == "assistant" else uv).append(e)
    return av, uv

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--summary")
    a = ap.parse_args()
    d = json.load(open(find_results(a.results)))
    tok = Tokenizer.from_file(a.tokenizer)
    ntok = lambda s: len(tok.encode(s, add_special_tokens=False).ids)
    def est(msgs):
        n = 0
        for m in msgs:
            s = f"<|im_start|>{m['role']}\n{m.get('content') or ''}"
            for t in m.get("tool_calls") or []: s += "\n" + json.dumps(t["function"])
            n += ntok(s + "<|im_end|>\n")
        return n
    policy = d["info"]["environment_info"]["policy"]
    guide = d["info"]["user_info"]["global_simulation_guidelines"]
    tasks = {t["id"]: t for t in d["tasks"]}
    def sys_agent(): return "You are a customer service agent that helps the user according to the <policy> provided below.\n<policy>\n" + policy + "\n</policy>"
    def sys_user(tid):
        ins = tasks[tid]["user_scenario"]["instructions"]
        return guide + "\n<scenario>\n" + (json.dumps(ins) if not isinstance(ins, str) else ins) + "\n</scenario>"
    raw = []   # (sim_idx, sim_id, turn, role, system, hist, max_tokens, rec_prompt)
    for si, s in enumerate(d["simulations"]):
        for i, m in enumerate(s["messages"]):
            u = m.get("usage")
            if m["role"] not in ("assistant", "user") or not u: continue
            av, uv = views(s["messages"], i)
            role = "agent" if m["role"] == "assistant" else "user"
            raw.append((si, s["id"], i, role, sys_agent() if role == "agent" else sys_user(s["task_id"]), av if role == "agent" else uv,
                        int(u["completion_tokens"]), int(u["prompt_tokens"])))
    # filler per role: median over each episode's first request of (recorded prompt - estimated prompt without filler)
    firsts, seen = {"agent": [], "user": []}, set()
    for si, sid, i, role, sy, h, mt, rp in raw:
        if (si, role) in seen: continue
        seen.add((si, role)); firsts[role].append(rp - est([{"role": "system", "content": sy}] + h))
    resid = {r: max(0, int(statistics.median(v))) for r, v in firsts.items()}
    unit = " tool_schema_stand_in"; per = ntok(unit * 100) / 100
    filler = {r: "\n[tool schema stand-in]" + unit * max(0, int(resid[r] / per)) for r in resid}
    n = 0; drift = []; ptok = ctok = 0; maxneed = 0
    with open(a.out, "w") as f:
        for si, sid, i, role, sy, h, mt, rp in raw:
            msgs = [{"role": "system", "content": sy + filler[role]}] + h
            e = est(msgs); drift.append((e - rp) / rp)
            row = {"req_id": n, "episode": si, "sim_id": sid, "turn": i, "role": role, "model": AGENT if role == "agent" else USER,
                   "messages": msgs, "max_tokens": mt, "recorded_prompt_tokens": rp, "est_prompt_tokens": e}
            f.write(json.dumps(row) + "\n"); n += 1; ptok += rp; ctok += mt; maxneed = max(maxneed, rp + mt, e + mt)
    drift.sort()
    summ = {"requests": n, "episodes": len(d["simulations"]), "agent_requests": sum(1 for r in raw if r[3] == "agent"),
            "user_requests": sum(1 for r in raw if r[3] == "user"), "recorded_prompt_tokens_total": ptok,
            "completion_tokens_total": ctok, "max_prompt_plus_completion": maxneed,
            "max_recorded_prompt": max(r[7] for r in raw), "max_completion": max(r[6] for r in raw),
            "filler_tokens_est": resid, "est_vs_recorded_prompt_drift_p5_p50_p95": [drift[int(len(drift) * q)] for q in (0.05, 0.5, 0.95 - 1e-9)]}
    print(json.dumps(summ, indent=1))
    if a.summary: json.dump(summ, open(a.summary, "w"), indent=1)

if __name__ == "__main__": main()
