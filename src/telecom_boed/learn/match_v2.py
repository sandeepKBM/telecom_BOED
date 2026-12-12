"""[telecom_boed] v2 of learn/build_sft.match_by_input (that module is immutable): pair EVERY episode with a sidecar group when the logged
input keys allow it, instead of dropping episodes whose inputs are shared with other episodes. Stdlib + telecom_boed only.

Why: at temperature 0 repeated trials of a task (and different tasks whose agent-visible text is identical) give identical in_sha keys, so
no content join can tell them apart. v1 kept only mutually-unique pairs plus tie blocks with IDENTICAL sidecar payloads; the rest were
dropped from every guess column (sftv2l t40: 43/160, base t40: 41/119).

Pairing order (documented, deterministic):
 1. mutually unique candidate pairs (same rule as v1).
 2. the remaining sims/groups form connected components of the candidate relation. A component is paired only if #sims == #groups
    (surplus orphan groups from killed in-flight episodes have a different turn count and are normally in no component).
 3. inside a component, trial identity is recoverable: sim.seed == the sidecar group's seeds.llm_seed (one seed per trial index). Pair
    within each seed class when the class has equal counts; classes with unequal counts are pooled and paired together.
 4. inside one (component, seed class) the RUN ORDER is the tiebreak: sims sorted by (start_time, id) against groups sorted by the file
    position of their first sidecar record (a group is appended while its episode runs, so first position ~ episode start). order="end"
    uses (end_time) vs last record position instead (used as a sensitivity check).
Each pair is tagged in info["how"]: "unique", "seed" (class of size 1: exact), or "order" (needed the run-order tiebreak).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional

from telecom_boed.learn.build_sft import sim_input_shas


def _find(p: dict, x):
    while p[x] != x:
        p[x] = p[p[x]]
        x = p[x]
    return x


def match_by_input_v2(sims: list[dict], sidecar: list[dict], order: str = "start") -> tuple[dict[str, list[dict]], dict]:
    """-> ({sim id: sidecar records}, info). info: n_sims, n_matched, how {sim id: tag}, n_unique/n_seed/n_order, unmatched [sim ids]."""
    if order not in ("start", "end"):
        raise ValueError("order must be 'start' or 'end'")
    groups: dict[Any, list[dict]] = {}
    first: dict[Any, int] = {}
    last: dict[Any, int] = {}
    for i, r in enumerate(sidecar):
        g = r.get("sim_id")
        groups.setdefault(g, []).append(r)
        first.setdefault(g, i)
        last[g] = i
    keys = {}
    for g, recs in groups.items():
        recs.sort(key=lambda r: r.get("turn", 0))
        ks = [(r.get("parse") or {}).get("in_sha") for r in recs]
        if any(ks):
            keys[g] = ks
    gseed = {g: (groups[g][0].get("seeds") or {}).get("llm_seed") for g in keys}
    cand: dict[str, list] = {}
    for s in sims:
        ss = sim_input_shas(s.get("messages") or [])
        for g, ks in keys.items():
            if len(ks) == len(ss) and all(k is None or k == x for k, x in zip(ks, ss)):
                cand.setdefault(s["id"], []).append(g)
    by_group: dict[Any, list[str]] = defaultdict(list)
    for sid, gs in cand.items():
        for g in gs:
            by_group[g].append(sid)
    out: dict[str, list[dict]] = {}
    how: dict[str, str] = {}
    for sid, gs in cand.items():
        if len(gs) == 1 and len(by_group[gs[0]]) == 1:
            out[sid] = groups[gs[0]]
            how[sid] = "unique"
    taken = {out[sid][0].get("sim_id") for sid in out}
    # components over the remaining sims / groups
    parent: dict = {}
    for sid, gs in cand.items():
        if sid in out:
            continue
        parent.setdefault(("s", sid), ("s", sid))
        for g in gs:
            if g in taken:
                continue
            parent.setdefault(("g", g), ("g", g))
            parent[_find(parent, ("s", sid))] = _find(parent, ("g", g))
    comps: dict = defaultdict(lambda: ([], []))
    for node in list(parent):
        comps[_find(parent, node)][0 if node[0] == "s" else 1].append(node[1])
    by_id = {s["id"]: s for s in sims}
    skey = (lambda s: (str(s.get("start_time")), s["id"])) if order == "start" else (lambda s: (str(s.get("end_time")), s["id"]))
    gkey = (lambda g: first[g]) if order == "start" else (lambda g: last[g])

    def pair(sids: list[str], gs: list, tag: str) -> None:
        for sid, g in zip(sorted(sids, key=lambda x: skey(by_id[x])), sorted(gs, key=gkey)):
            out[sid] = groups[g]
            how[sid] = tag

    for sids, gs in comps.values():
        if len(sids) != len(gs):
            continue
        classes: dict = defaultdict(lambda: ([], []))
        for sid in sids:
            classes[by_id[sid].get("seed")][0].append(sid)
        for g in gs:
            classes[gseed.get(g)][1].append(g)
        rest_s, rest_g = [], []
        for ss_, gg_ in classes.values():
            if len(ss_) == len(gg_):
                pair(ss_, gg_, "seed" if len(ss_) == 1 else "order")
            else:
                rest_s += ss_
                rest_g += gg_
        if len(rest_s) == len(rest_g) and rest_s:
            pair(rest_s, rest_g, "order")
    info = {"n_sims": len(sims), "n_matched": len(out), "how": how,
            "n_unique": sum(v == "unique" for v in how.values()), "n_seed": sum(v == "seed" for v in how.values()),
            "n_order": sum(v == "order" for v in how.values()), "unmatched": [s["id"] for s in sims if s["id"] not in out]}
    return out, info


def match_v2(sims: list[dict], sidecar: list[dict], order: str = "start") -> tuple[dict[str, list[dict]], dict]:
    """Runs with logged in_sha keys: match_by_input_v2. Older runs: build_sft.match_all (unchanged behaviour)."""
    if any((r.get("parse") or {}).get("in_sha") for r in sidecar):
        return match_by_input_v2(sims, sidecar, order)
    from telecom_boed.learn.build_sft import match_all

    m, _ = match_all(sims, sidecar)
    return m, {"n_sims": len(sims), "n_matched": len(m), "how": {k: "legacy" for k in m}, "n_unique": len(m), "n_seed": 0, "n_order": 0,
               "unmatched": [s["id"] for s in sims if s["id"] not in m]}
