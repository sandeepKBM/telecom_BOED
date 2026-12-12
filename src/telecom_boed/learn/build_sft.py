"""[telecom_boed] S0 C5: build SFT episodes (agent-visible OpenAI-format messages + guess targets) from teacher run dirs.

Each run dir has results.json + sidecar.jsonl (sidecar records carry parse.belief.fault_marginals, S0 C1). Episodes are joined to sidecar
records with eval/metrics.match_sidecar. An episode is kept iff reward == 1, no tool message has an error, every agent turn has a non-empty
`fault_marginals`, the task id is train-safe (no test-40 id / fault set) and is not a dev20 task.
Messages: system = internals.prompts.system_prompt(policy_with_guess(policy)); history = agent-visible messages (prompts.is_agent_visible /
to_openai), tool-call arguments as dicts for the HF template; EVERY decision turn's content = format_guess(its record's marginals) + "\\n" +
original content (just the guess for a pure tool call); the scripted greeting is left as is and is not trained. train_idx = message indices
(into `messages`, system = 0) of the decision turns. Rows: {task_id, trial, run, messages, tools, train_idx}.

CLI: python -m telecom_boed.learn.build_sft RUN_DIR [RUN_DIR ...] --out sft.jsonl --stats sft_stats.json   (needs TAU2_DATA_DIR for the 13 tools)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from telecom_boed.eval import metrics
from telecom_boed.internals import capture, prompts
from telecom_boed.learn import splits as S
from telecom_boed.learn.guess import format_guess, policy_with_guess
from telecom_boed.tau2_ext import register

REASONS = ("unmatched", "reward_not_1", "tool_error", "missing_marginals", "not_train_safe", "dev_task", "dev_faultset", "bad_task_id")


@lru_cache(maxsize=None)
def _dev_faults(dev_ids: frozenset) -> frozenset:
    """Fault SETS of the dev tasks (any intent): a training episode sharing one is dropped (review fix 2026-11-16)."""
    return frozenset(frozenset(metrics.parse_task_id(t)[1]) for t in dev_ids)


@lru_cache(maxsize=None)
def _train_safe(task_id: str) -> bool:
    return register.train_safe([task_id])


# Which sidecar field gives the guess target: "label" = parse.belief.fault_marginals (hyp_key of merged particles: unreliable after
# repairs), "origin" = parse.belief.fault_origin_marginals (filter.fault_origin_marginals: kept through merges; sidecars from 2026-11-26 on).
MARGINALS = {"label": "fault_marginals", "origin": "fault_origin_marginals"}
_FIELD = ["fault_marginals"]


def _marginals(rec: dict) -> Optional[dict]:
    fm = ((rec.get("parse") or {}).get("belief") or {}).get(_FIELD[0])
    return fm if isinstance(fm, dict) and fm else None


def _rec_sig(rec: dict) -> tuple[Optional[bool], Optional[str], Optional[str]]:
    """(is tool call | None unknown, tool name | None, text | None) of one sidecar record. Covers boed-script lookup/goodbye records that have no
    `chosen` (metrics._sc_signature reads them as (None, None), which never equals a tool turn)."""
    tool, text = metrics._sc_signature(rec)
    dec = rec.get("decision") or {}
    ch = dec.get("chosen") or {}
    em = (rec.get("parse") or {}).get("emitted")
    if ch.get("kind") in ("agent_tool", "transfer"):
        return True, tool, None
    if ch or isinstance(em, dict):
        kind = em.get("kind") if isinstance(em, dict) else ch.get("kind")
        return (tool is not None) or kind in ("agent_tool", "transfer"), tool, text
    if dec.get("mode") == "script":
        if dec.get("phase") == "lookup":
            return dec.get("step") == "call", None, text
        if dec.get("phase") == "goodbye":
            return False, None, None
    return None, tool, text


def relaxed_match(sims: list[dict], sidecar: list[dict], skip_sims: set, skip_groups: set) -> dict[str, list[dict]]:
    """Fallback join for the sims match_sidecar left unmatched (boed-script teacher runs): same number of agent turns, tool/text kind and tool
    name where the record has them, text where it has it. A pair is kept only if it is MUTUALLY UNIQUE (one candidate group for the sim and one
    candidate sim for the group); ambiguous pairs stay unmatched, so a wrong marginal is never attached to an episode."""
    groups: dict[Any, list[dict]] = {}
    for r in sidecar:
        groups.setdefault(r.get("sim_id"), []).append(r)
    for g in groups.values():
        g.sort(key=lambda r: r.get("turn", 0))
    sigs = {gid: [_rec_sig(r) for r in recs] for gid, recs in groups.items() if gid not in skip_groups}
    cand: dict[str, list] = {}
    for s in sims:
        if s["id"] in skip_sims:
            continue
        msgs = s.get("messages") or []
        turns = [msgs[i] for i in metrics.agent_turn_indices(msgs)]
        for gid, sg in sigs.items():
            if len(sg) != len(turns):
                continue
            ok = True
            for m, (is_tool, tool, text) in zip(turns, sg):
                tcs = m.get("tool_calls") or []
                if is_tool is not None and is_tool != bool(tcs):
                    ok = False
                elif tool is not None and tcs and tcs[0].get("name") != tool:
                    ok = False
                elif text is not None and not tcs and " ".join((m.get("content") or "").split()) != text:
                    ok = False
                if not ok:
                    break
            if ok:
                cand.setdefault(s["id"], []).append(gid)
    by_group: dict[Any, list[str]] = {}
    for sid, gs in cand.items():
        for g in gs:
            by_group.setdefault(g, []).append(sid)
    return {sid: groups[gs[0]] for sid, gs in cand.items() if len(gs) == 1 and len(by_group[gs[0]]) == 1}


def sim_input_shas(messages: list[dict]) -> list[Optional[str]]:
    """Per agent turn of a results.json episode: the same key as tau2_ext.agents.input_sha (agent-visible user text / assistant-requested
    tool results since the previous assistant message, joined by \\x1e, sha1[:16])."""
    out: list[Optional[str]] = []
    turns = set(metrics.agent_turn_indices(messages))
    buf: list[str] = []
    for i, m in enumerate(messages):
        if m.get("role") == "assistant":
            if i in turns:
                out.append(hashlib.sha1("\x1e".join(buf).encode()).hexdigest()[:16] if buf else None)
            buf = []
        elif prompts.is_agent_visible(m):
            buf.append(m.get("content") or "")
    return out


def match_by_input(sims: list[dict], sidecar: list[dict]) -> dict[str, list[dict]]:
    """Exact join on the logged `parse.in_sha` keys (runs from 2026-11-16 on): a sidecar group pairs with a sim when the turn counts are
    equal and every logged key equals the sim's key at that turn (at least one key logged); kept only if MUTUALLY UNIQUE."""
    groups: dict[Any, list[dict]] = {}
    for r in sidecar:
        groups.setdefault(r.get("sim_id"), []).append(r)
    keys = {}
    for gid, recs in groups.items():
        recs.sort(key=lambda r: r.get("turn", 0))
        ks = [(r.get("parse") or {}).get("in_sha") for r in recs]
        if any(ks):
            keys[gid] = ks
    cand: dict[str, list] = {}
    for s in sims:
        ss = sim_input_shas(s.get("messages") or [])
        for gid, ks in keys.items():
            if len(ks) == len(ss) and all(k is None or k == x for k, x in zip(ks, ss)):
                cand.setdefault(s["id"], []).append(gid)
    by_group: dict[Any, list[str]] = {}
    for sid, gs in cand.items():
        for g in gs:
            by_group.setdefault(g, []).append(sid)
    out = {sid: groups[gs[0]] for sid, gs in cand.items() if len(gs) == 1 and len(by_group[gs[0]]) == 1}
    # Exact duplicates (repeated trials with identical inputs): a tie block of k sims x k groups where every sim is a candidate of every group
    # and the groups carry IDENTICAL content (all fields but the ids/timings) is paired in sorted order -- any pairing gives the same values.
    seen: set = set()
    for sid, gs in cand.items():
        if sid in out or sid in seen:
            continue
        gset = set(gs)
        sids = sorted({x for g in gs for x in by_group[g]})
        if len(sids) != len(gset) or any(set(cand.get(x, [])) != gset for x in sids):
            continue
        payload = {json.dumps([_content(r) for r in groups[g]], sort_keys=True, default=str) for g in gset}
        if len(payload) == 1:
            for x, g in zip(sids, sorted(gset, key=str)):
                out[x] = groups[g]
        seen.update(sids)
    return out


def _content(r: dict) -> dict:
    """The parts of a sidecar record that build_sft / guess_eval read (parse: marginals, raw content, guess; the posterior top-k).
    decision/scores/timings are left out: they carry wall-clock values (elapsed_ms, budget overrun) that differ between identical repeats."""
    return {"parse": r.get("parse"), "posterior_topk": r.get("posterior_topk"), "turn": r.get("turn")}


def match_all(sims: list[dict], sidecar: list[dict]) -> tuple[dict[str, list[dict]], int]:
    """sim id -> its sidecar records. Runs with logged input keys: match_by_input only (exact). Older runs: metrics.match_sidecar first, then
    relaxed_match for the rest. -> (matches, n matched by the first-stage matcher)."""
    if any((r.get("parse") or {}).get("in_sha") for r in sidecar):
        exact = match_by_input(sims, sidecar)
        return exact, len(exact)
    strict = metrics.match_sidecar(sims, sidecar)
    used = {r[0].get("sim_id") for r in strict.values() if r}
    # review fix 2026-11-16: the relaxed join runs only when every sidecar group has a sim and vice versa (no aborted/retried episode left
    # an orphan group that could pair uniquely with the wrong sim); otherwise only strict matches are used.
    if len({r.get("sim_id") for r in sidecar}) != len(sims):
        return dict(strict), len(strict)
    return {**relaxed_match(sims, sidecar, set(strict), used), **strict}, len(strict)


def episode_rows(sim: dict, recs: Optional[list], policy: str, tools: list, dev_ids: set, run: str = "",
                 keep_user_tool_errors: bool = False) -> tuple[Optional[dict], Optional[str]]:
    """(row, None) or (None, drop reason)."""
    tid = sim.get("task_id", "")
    msgs = sim.get("messages") or []
    if metrics.parse_task_id(tid)[0] == "unknown":
        return None, "bad_task_id"
    if tid in dev_ids:
        return None, "dev_task"
    if frozenset(metrics.parse_task_id(tid)[1]) in _dev_faults(frozenset(dev_ids)):
        return None, "dev_faultset"
    if not _train_safe(tid):
        return None, "not_train_safe"
    if recs is None:
        return None, "unmatched"
    ri = sim.get("reward_info") or {}
    if ri.get("reward") is None or float(ri["reward"]) != 1.0:
        return None, "reward_not_1"
    # keep_user_tool_errors: a failed CUSTOMER-side tool call (requestor "user", e.g. a made-up argument at customer temp 0.7) is not
    # agent-visible (prompts.is_agent_visible), so it is not in the row; only agent-side errors then drop the episode.
    if any(m.get("role") == "tool" and m.get("error") and not (keep_user_tool_errors and m.get("requestor") == "user") for m in msgs):
        return None, "tool_error"
    turn_idx = metrics.agent_turn_indices(msgs)
    fms = [_marginals(r) for r in recs]
    if len(fms) != len(turn_idx) or any(f is None for f in fms):
        return None, "missing_marginals"
    sys_msg = {"role": "system", "content": prompts.system_prompt(policy_with_guess(policy))}
    out: list[dict] = [sys_msg]
    train_idx: list[int] = []
    turn_pos = {i: n for n, i in enumerate(turn_idx)}
    for i, m in enumerate(msgs):
        if not prompts.is_agent_visible(m):
            continue
        o = prompts.to_openai(m)
        if m["role"] == "assistant" and i in turn_pos:
            orig = (o.get("content") or "").strip()
            o["content"] = format_guess(fms[turn_pos[i]]) + (("\n" + orig) if orig else "")
            train_idx.append(len(out))
        out.append(o)
    hf = capture.hf_messages(out)
    return {"task_id": tid, "trial": sim.get("trial", 0), "run": run, "messages": hf, "tools": tools, "train_idx": train_idx}, None


def build(run_dirs: list[str], policy: str, tools: list, dev_ids: set, source: Optional[str] = None,
          marginals: str = "label", keep_user_tool_errors: bool = False) -> tuple[list[dict], dict]:
    """source: tag for every row (learn/sources.SOURCES); None -> from each run's config name (sources.source_for_run).
    marginals: "label" | "origin" (MARGINALS); episodes whose records lack the chosen field drop as they would without marginals."""
    _FIELD[0] = MARGINALS[marginals]
    from telecom_boed.learn.sources import source_for_run
    rows: list[dict] = []
    by_source: Counter = Counter()
    dropped: Counter = Counter()
    per_intent: Counter = Counter()
    seen_intent: Counter = Counter()
    n_eps = n_matched = n_strict = n_turns = 0
    for rd in run_dirs:
        run = metrics.load_run(rd)
        sims = run["results"].get("simulations", [])
        match, n_s = match_all(sims, run["sidecar"])
        n_strict += n_s
        n_eps += len(sims)
        n_matched += len(match)
        for sim in sims:
            seen_intent[metrics.parse_task_id(sim.get("task_id", ""))[0]] += 1
            row, why = episode_rows(sim, match.get(sim["id"]), policy, tools, dev_ids, run=run["name"], keep_user_tool_errors=keep_user_tool_errors)
            if row is None:
                dropped[why] += 1
                continue
            row["source"] = source_for_run(run["name"], source)
            by_source[row["source"]] += 1
            rows.append(row)
            per_intent[metrics.parse_task_id(row["task_id"])[0]] += 1
            n_turns += len(row["train_idx"])
    stats = {"run_dirs": [str(d) for d in run_dirs], "episodes_seen": n_eps, "episodes_matched_to_sidecar": n_matched,
             "match_rate": (n_matched / n_eps) if n_eps else None, "matched_by_metrics_match_sidecar": n_strict, "episodes_kept": len(rows),
             "dropped_by_reason": {r: dropped.get(r, 0) for r in REASONS}, "trained_turns": n_turns,
             "kept_by_intent": dict(per_intent), "seen_by_intent": dict(seen_intent), "kept_by_source": dict(by_source), "marginals": marginals, "keep_user_tool_errors": keep_user_tool_errors}
    return rows, stats


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--splits", default=str(S.SPLIT_FILE))
    ap.add_argument("--source", default=None, help="tag every row with this source (default: from each run's config name)")
    ap.add_argument("--marginals", choices=sorted(MARGINALS), default="label", help="guess target field (see MARGINALS)")
    ap.add_argument("--keep-user-tool-errors", action="store_true", help="do not drop episodes whose only tool errors are customer-side")
    a = ap.parse_args(argv)
    from telecom_boed import paths  # noqa: F401  (TAU2_DATA_DIR must already be exported: tau2 reads it at import)
    policy, tools = prompts.load_env_inputs()
    dev = set(S.load_splits(a.splits)["dev20"])
    rows, stats = build(a.run_dirs, policy, tools, dev, source=a.source, marginals=a.marginals, keep_user_tool_errors=a.keep_user_tool_errors)
    prompts.write_jsonl(rows, a.out)
    Path(a.stats).write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
