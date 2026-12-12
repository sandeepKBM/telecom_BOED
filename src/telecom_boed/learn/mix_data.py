"""[telecom_boed] S6: one SFT data file from several row files (build_sft / build_dagger outputs), with a cap per source.

sft_train.py takes one --data file. Rows keep their `source` tag (learn/sources.py); a row without one is tagged from --default-source.
Per source, at most --cap SOURCE=N rows are kept (seeded sample, file order otherwise preserved); --drop SOURCE removes a source.
Which mixture to train on is a user decision; this tool only builds and counts it.

CLI: python -m telecom_boed.learn.mix_data IN.jsonl [IN.jsonl ...] --out MIX.jsonl --stats MIX_stats.json [--cap star=500] [--drop oracle]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from telecom_boed.learn.sources import SOURCES

SEED = 20261126


def _read(p: str) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def mix(files: list[str], caps: dict[str, int], drop: set[str], default_source: str = "teacher", seed: int = SEED) -> tuple[list[dict], dict]:
    bad = (set(caps) | drop) - set(SOURCES)
    if bad:
        raise ValueError(f"unknown source(s) {sorted(bad)}; valid: {SOURCES}")
    rows: list[dict] = []
    for f in files:
        for r in _read(f):
            r.setdefault("source", default_source)
            rows.append(r)
    seen_by: Counter = Counter(r["source"] for r in rows)
    keep_idx: set[int] = set()
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["source"]].append(i)
    rng = random.Random(seed)
    for src, idx in sorted(groups.items()):
        if src in drop:
            continue
        cap = caps.get(src)
        keep_idx.update(idx if cap is None or cap >= len(idx) else rng.sample(idx, cap))
    out = [rows[i] for i in sorted(keep_idx)]
    h = hashlib.md5("".join(json.dumps(r, sort_keys=True) for r in out).encode()).hexdigest()
    stats = {"inputs": files, "seed": seed, "caps": caps, "dropped_sources": sorted(drop), "rows_in_by_source": dict(seen_by),
             "rows_out_by_source": dict(Counter(r["source"] for r in out)), "rows_out": len(out),
             "turns_out": sum(len(r.get("train_idx") or []) for r in out), "md5_rows": h}
    return out, stats


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--cap", action="append", default=[], help="SOURCE=N (repeatable)")
    ap.add_argument("--drop", action="append", default=[], help="SOURCE (repeatable)")
    ap.add_argument("--default-source", default="teacher")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    caps = {k: int(v) for k, v in (c.split("=", 1) for c in a.cap)}
    rows, stats = mix(a.inputs, caps, set(a.drop), a.default_source, a.seed)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    Path(a.stats).write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
