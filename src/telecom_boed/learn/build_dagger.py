"""[telecom_boed] S4 D2: DAgger rows from student runs (`boed-guess-dagger`: sidecar `parse.teacher` = the shadow teacher's label of every turn).

One row per selected student turn t: system = system_prompt(policy_with_guess(policy)) (as build_sft); history = the student's agent-visible
messages before turn t, where every earlier student assistant turn carries its RAW content (sidecar `parse.raw_content`: the model saw its own
guess) and its tool calls as emitted; target (the last message) = format_guess(shadow-belief marginals of that record) + "\\n" + the teacher's
text, or the teacher's tool call with the guess line only (exactly build_sft's target format). train_idx = [index of the target].
Episodes: joined with build_sft.match_all (in_sha); bad task id / dev20 task / dev fault set / test-40 (not train-safe) / unmatched are dropped
exactly as build_sft does. No reward filter (the student mostly fails; its states are the point).
Turn selection per episode: student action != teacher label (tool name + arguments, tool vs text, or different text) -> kept ("disagree");
agreeing turns kept with probability AGREE_P (hash of seed, task id, trial, turn); an identical (last-K-messages, label) state is kept at most
MAX_DUP times; at most MAX_ROWS per episode (disagreeing rows first); rows over max_len (needs a tokenizer) and labels with `err` are dropped.
CLI: python -m telecom_boed.learn.build_dagger RUN_DIR [...] --out dagger.jsonl --stats dagger_stats.json [--tok-dir DIR --max-len N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from telecom_boed.eval import metrics
from telecom_boed.internals import capture, prompts
from telecom_boed.learn import render as R
from telecom_boed.learn import splits as S
from telecom_boed.learn.build_sft import _dev_faults, _train_safe, match_all
from telecom_boed.learn.guess import format_guess, policy_with_guess

AGREE_P = 0.2
MAX_DUP = 2
MAX_ROWS = 30
SUFFIX_K = 4
SEED = 20261116
EP_DROPS = ("bad_task_id", "dev_task", "dev_faultset", "not_train_safe", "unmatched")
ROW_REASONS = ("disagree", "agree_sampled", "dropped_agree_not_sampled", "dropped_loop_dup", "dropped_cap", "dropped_too_long",
               "dropped_teacher_err", "dropped_no_teacher")


def _norm(s: Optional[str]) -> str:
    return " ".join((s or "").split())


def _student_action(m: dict) -> tuple:
    tcs = m.get("tool_calls") or []
    if tcs:
        return ("tool", tcs[0].get("name"), json.dumps(tcs[0].get("arguments") or {}, sort_keys=True))
    return ("text", _norm(m.get("content")))


def _label_action(t: dict) -> tuple:
    if t.get("kind") == "tool":
        return ("tool", t.get("tool"), json.dumps(t.get("arguments") or {}, sort_keys=True))
    return ("text", _norm(t.get("content")))


def agrees(student_msg: dict, teacher: dict) -> bool:
    return _student_action(student_msg) == _label_action(teacher)


def _u(seed: int, tid: str, trial: Any, turn: int) -> float:
    h = hashlib.sha1(f"{seed}|{tid}|{trial}|{turn}".encode()).hexdigest()
    return int(h[:12], 16) / float(16 ** 12)


def _sig(m: dict) -> tuple:
    tcs = m.get("tool_calls") or []
    return (m.get("role"), _norm(m.get("content")), tuple((t.get("name"), json.dumps(t.get("arguments") or {}, sort_keys=True)) for t in tcs))


def _target(tid: str, turn: int, marginals: dict, teacher: dict) -> dict:
    guess = format_guess(marginals)
    if teacher.get("kind") == "tool":
        cid = "call_" + hashlib.sha1(f"{tid}|{turn}".encode()).hexdigest()[:12]
        return {"role": "assistant", "content": guess,
                "tool_calls": [{"id": cid, "name": teacher["tool"], "arguments": teacher.get("arguments") or {}}]}
    text = (teacher.get("content") or "").strip()
    return {"role": "assistant", "content": guess + (("\n" + text) if text else "")}


def episode_dagger_rows(sim: dict, recs: Optional[list], policy: str, tools: list, dev_ids: set, run: str = "", seed: int = SEED,
                        tok: Any = None, max_len: int = 16384) -> tuple[list[dict], Optional[str], Counter, dict]:
    """-> (rows, episode drop reason | None, row-reason counts, {phase: [n, n_agree]} over every labelled turn)."""
    tid = sim.get("task_id", "")
    msgs = sim.get("messages") or []
    cnt: Counter = Counter()
    phases: dict = {}
    if metrics.parse_task_id(tid)[0] == "unknown":
        return [], "bad_task_id", cnt, phases
    if tid in dev_ids:
        return [], "dev_task", cnt, phases
    if frozenset(metrics.parse_task_id(tid)[1]) in _dev_faults(frozenset(dev_ids)):
        return [], "dev_faultset", cnt, phases
    if not _train_safe(tid):
        return [], "not_train_safe", cnt, phases
    if recs is None:
        return [], "unmatched", cnt, phases
    recs = sorted(recs, key=lambda r: r.get("turn", 0))
    turn_idx = metrics.agent_turn_indices(msgs)
    if len(recs) != len(turn_idx):
        return [], "unmatched", cnt, phases
    sys_msg = {"role": "system", "content": prompts.system_prompt(policy_with_guess(policy))}
    hist: list[dict] = [sys_msg]  # openai-format history so far
    sigs: list[tuple] = []
    turn_pos = {i: n for n, i in enumerate(turn_idx)}
    cands: list[tuple[int, str, dict, tuple]] = []  # (turn n, reason, row, state key)
    for i, m in enumerate(msgs):
        if not prompts.is_agent_visible(m):
            continue
        o = prompts.to_openai(m)
        n = turn_pos.get(i)
        if n is not None:
            rec = recs[n]
            parse = rec.get("parse") or {}
            t = parse.get("teacher")
            fm = (parse.get("belief") or {}).get("fault_marginals")
            if not isinstance(t, dict) or not t.get("kind"):
                cnt["dropped_no_teacher"] += 1
            elif t.get("err"):
                cnt["dropped_teacher_err"] += 1
            elif not isinstance(fm, dict) or not fm:
                cnt["dropped_no_teacher"] += 1
            else:
                ok = agrees(m, t)
                ph = phases.setdefault(t.get("phase") or "none", [0, 0])
                ph[0] += 1
                ph[1] += int(ok)
                if ok and _u(seed, tid, sim.get("trial", 0), n) >= AGREE_P:
                    cnt["dropped_agree_not_sampled"] += 1
                else:
                    messages = capture.hf_messages(hist + [prompts.to_openai({**_target(tid, n, fm, t)})])
                    key = (tuple(sigs[-SUFFIX_K:]), _label_action(t))
                    row = {"task_id": tid, "trial": sim.get("trial", 0), "run": run, "messages": messages, "tools": tools,
                           "train_idx": [len(hist)], "turn": n, "reason": "agree_sampled" if ok else "disagree", "phase": t.get("phase")}
                    cands.append((n, row["reason"], row, key))
            raw = parse.get("raw_content")
            if isinstance(raw, str):
                o["content"] = raw  # the model saw its own raw guess
            elif o.get("content") is None:
                o["content"] = ""
        hist.append(o)
        sigs.append(_sig(o))
    kept: list[tuple[int, str, dict]] = []
    seen: Counter = Counter()
    for n, reason, row, key in cands:
        seen[key] += 1
        if seen[key] > MAX_DUP:
            cnt["dropped_loop_dup"] += 1
        else:
            kept.append((n, reason, row))
    if len(kept) > MAX_ROWS:
        order = sorted(kept, key=lambda x: (x[1] != "disagree", x[0]))
        cnt["dropped_cap"] += len(kept) - MAX_ROWS
        kept = sorted(order[:MAX_ROWS], key=lambda x: x[0])
    rows: list[dict] = []
    for n, reason, row in kept:
        if tok is not None:
            samples, _ = R.render_episode(tok, row["messages"], row["tools"], row["train_idx"], max_len=max_len)
            if not samples:
                cnt["dropped_too_long"] += 1
                continue
        cnt[reason] += 1
        rows.append(row)
    return rows, None, cnt, phases


def build(run_dirs: list[str], policy: str, tools: list, dev_ids: set, seed: int = SEED, tok: Any = None, max_len: int = 16384,
          source: Optional[str] = None) -> tuple[list[dict], dict]:
    """source: tag for every row (learn/sources.SOURCES); None -> from each run's config name (sources.source_for_run)."""
    from telecom_boed.learn.sources import source_for_run
    by_source: Counter = Counter()
    rows: list[dict] = []
    ep_drop: Counter = Counter()
    row_reasons: Counter = Counter()
    per_intent: Counter = Counter()
    seen_intent: Counter = Counter()
    phase_tot: dict = {}
    n_eps = n_matched = 0
    for rd in run_dirs:
        run = metrics.load_run(rd)
        sims = run["results"].get("simulations", [])
        match, _ = match_all(sims, run["sidecar"])
        n_eps += len(sims)
        n_matched += len(match)
        for sim in sims:
            seen_intent[metrics.parse_task_id(sim.get("task_id", ""))[0]] += 1
            r, why, cnt, phases = episode_dagger_rows(sim, match.get(sim["id"]), policy, tools, dev_ids, run=run["name"], seed=seed, tok=tok, max_len=max_len)
            if why:
                ep_drop[why] += 1
                continue
            row_reasons.update(cnt)
            for ph, (a, b) in phases.items():
                x = phase_tot.setdefault(ph, [0, 0])
                x[0] += a
                x[1] += b
            for row in r:
                per_intent[metrics.parse_task_id(row["task_id"])[0]] += 1
                row["source"] = source_for_run(run["name"], source)
                by_source[row["source"]] += 1
            rows += r
    stats = {"run_dirs": [str(d) for d in run_dirs], "seed": seed, "episodes_seen": n_eps, "episodes_matched_to_sidecar": n_matched,
             "episodes_dropped": {r: ep_drop.get(r, 0) for r in EP_DROPS}, "rows": len(rows),
             "rows_by_reason": {r: row_reasons.get(r, 0) for r in ROW_REASONS}, "rows_by_intent": dict(per_intent),
             "seen_by_intent": dict(seen_intent), "rows_by_source": dict(by_source), "teacher_phase_counts": {p: v[0] for p, v in sorted(phase_tot.items())},
             "student_agreement_by_phase": {p: {"n": v[0], "agree": v[1], "rate": (v[1] / v[0]) if v[0] else None} for p, v in sorted(phase_tot.items())},
             "params": {"agree_p": AGREE_P, "max_dup": MAX_DUP, "max_rows": MAX_ROWS, "suffix_k": SUFFIX_K, "max_len": max_len if tok is not None else None}}
    return rows, stats


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--splits", default=str(S.SPLIT_FILE))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tok-dir", default=None, help="tokenizer dir for the max_len check (default: R.find_tokenizer_dir(); none found -> no length check)")
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--source", default=None, help="tag every row with this source (default: from each run's config name)")
    a = ap.parse_args(argv)
    from telecom_boed import paths  # noqa: F401  (TAU2_DATA_DIR must already be exported: tau2 reads it at import)
    policy, tools = prompts.load_env_inputs()
    dev = set(S.load_splits(a.splits)["dev20"])
    d = a.tok_dir or R.find_tokenizer_dir()
    tok = R.load_tokenizer(d) if d else None
    rows, stats = build(a.run_dirs, policy, tools, dev, seed=a.seed, tok=tok, max_len=a.max_len, source=a.source)
    stats["tokenizer_dir"] = str(d) if d else None
    prompts.write_jsonl(rows, a.out)
    Path(a.stats).write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
