#!/usr/bin/env python3
"""[telecom_boed] s7 TP bench: async replay client. Replays requests.jsonl (from s7_tp_bench_build.py) against 1..N OpenAI-compatible vLLM servers.
Concurrency = number of lanes; a lane runs one episode at a time and sends that episode's requests sequentially (like tau2 at
max_concurrency=C). A lane takes the next unfinished episode (file order) and pins it to the server with the fewest active episodes
(ties -> lowest index), so prefix caching works within an episode. Every request: temperature 0, ignore_eos, max_tokens = recorded.
Writes one jsonl row per request and a summary json (wall, out tok/s, p50/p95 latency, errors).
Usage: s7_tp_bench_client.py --requests F --urls http://127.0.0.1:8741,http://127.0.0.1:8742 --concurrency 8 --out-jsonl X --summary Y [--episodes N] [--arm NAME]
"""
import argparse, asyncio, collections, json, time
import aiohttp

def pct(v, q):
    if not v: return None
    v = sorted(v); return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]

async def main(a):
    eps = collections.OrderedDict()
    for line in open(a.requests):
        r = json.loads(line); eps.setdefault(r["episode"], []).append(r)
        if a.episodes and len(eps) > a.episodes and r["episode"] not in list(eps)[:a.episodes]:
            eps.pop(r["episode"]); break
    queue = collections.deque(eps.values())
    urls = [u.rstrip("/") for u in a.urls.split(",")]
    active = [0] * len(urls); rows = []
    out = open(a.out_jsonl, "w")
    conn = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=a.req_timeout)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as sess:
        async def one(r, si):
            body = {"model": r["model"], "messages": r["messages"], "max_tokens": r["max_tokens"], "temperature": 0.0,
                    "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}}
            t0 = time.perf_counter(); row = {"req_id": r["req_id"], "episode": r["episode"], "turn": r["turn"], "role": r["role"],
                                           "server": si, "max_tokens": r["max_tokens"], "start_s": t0 - T0}
            try:
                async with sess.post(urls[si] + "/v1/chat/completions", json=body) as resp:
                    txt = await resp.text()
                    if resp.status != 200: row.update(ok=False, error=f"{resp.status} {txt[:300]}")
                    else:
                        u = json.loads(txt)["usage"]; row.update(ok=True, completion_tokens=u["completion_tokens"], prompt_tokens=u["prompt_tokens"])
            except Exception as e:
                row.update(ok=False, error=repr(e)[:300])
            row["latency_s"] = time.perf_counter() - t0
            out.write(json.dumps(row) + "\n"); rows.append(row)
        async def lane():
            while queue:
                ep = queue.popleft(); si = min(range(len(urls)), key=lambda i: (active[i], i)); active[si] += 1
                try:
                    for r in ep: await one(r, si)
                finally: active[si] -= 1
        if a.warmup:   # one cheap request per server so the first measured request is not a cold connection
            for u in urls:
                try:
                    async with sess.get(u + "/health") as _: pass
                except Exception: pass
        T0 = time.perf_counter()
        await asyncio.gather(*[lane() for _ in range(a.concurrency)])
        wall = time.perf_counter() - T0
    out.close()
    ok = [r for r in rows if r["ok"]]; lat = [r["latency_s"] for r in ok]
    ctok = sum(r["completion_tokens"] for r in ok)
    s = {"arm": a.arm, "concurrency": a.concurrency, "servers": len(urls), "episodes": len(eps), "requests": len(rows), "ok": len(ok),
         "errors": len(rows) - len(ok), "wall_s": wall, "completion_tokens": ctok, "out_tok_per_s": ctok / wall if wall else None,
         "prompt_tokens": sum(r["prompt_tokens"] for r in ok), "latency_p50_s": pct(lat, .5), "latency_p95_s": pct(lat, .95),
         "latency_mean_s": sum(lat) / len(lat) if lat else None,
         "token_count_mismatch": sum(1 for r in ok if r["completion_tokens"] != r["max_tokens"]),
         "first_error": next((r["error"] for r in rows if not r["ok"]), None)}
    json.dump(s, open(a.summary, "w"), indent=1); print(json.dumps(s))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--requests", required=True); p.add_argument("--urls", required=True); p.add_argument("--concurrency", type=int, required=True)
    p.add_argument("--out-jsonl", required=True); p.add_argument("--summary", required=True); p.add_argument("--episodes", type=int, default=0)
    p.add_argument("--arm", default=""); p.add_argument("--req-timeout", type=float, default=900); p.add_argument("--warmup", type=int, default=1)
    asyncio.run(main(p.parse_args()))
