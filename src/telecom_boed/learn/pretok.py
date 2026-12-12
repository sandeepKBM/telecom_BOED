"""Pre-tokenized SFT data: render SFT rows once (CPU, any host) so the GPU job skips `sft_train.load_samples`.

build: rows jsonl -> <out>.npz (flat int32 ids/labels + int64 offsets, same sample order as load_samples) + <out>.meta.json.
load:  checks the data file md5, max_len and the tokenizer files md5 against the meta, then returns render.Sample objects
       (pieces empty; sft_train does not read them) and the same data stats dict load_samples returns.

CLI: python -m telecom_boed.learn.pretok --data sft.jsonl --tok_dir <snapshot> --out <prefix> [--max_len 16384] [--procs 8]
     python -m telecom_boed.learn.pretok --hash <prefix> [--rows N]   # sha256 over the first N rows' samples (parity check)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

TOK_FILES = ("tokenizer.json", "tokenizer_config.json")
_MODE = {"episode": 0, "turns": 1}
_TOK: Any = None


def md5_file(p: str | Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def tok_md5(tok_dir: str | Path) -> dict:
    return {n: md5_file(Path(tok_dir) / n) for n in TOK_FILES if (Path(tok_dir) / n).exists()}


def _init(tok_dir: str) -> None:
    global _TOK
    from telecom_boed.learn import render as R

    _TOK = R.load_tokenizer(tok_dir)


def _render_line(args: tuple[str, int]) -> tuple[list[tuple[list[int], list[int], str, int]], dict]:
    from telecom_boed.learn import render as R

    line, max_len = args
    row = json.loads(line)
    ss, s = R.render_episode(_TOK, row["messages"], row["tools"], row["train_idx"], max_len=max_len)
    return [(x.input_ids, x.labels, x.mode, x.n_target) for x in ss if x.n_target > 0], s


def render_rows(lines: Sequence[str], tok_dir: str, max_len: int, procs: int = 1) -> tuple[list[tuple], dict]:
    """Same accounting as sft_train.load_samples, in file order."""
    st = {"episodes": 0, "episode_mode": 0, "turn_mode_episodes": 0, "dropped_too_long": 0, "joint_mismatch": 0}
    jobs = [(ln, max_len) for ln in lines if ln.strip()]
    if procs > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(procs, initializer=_init, initargs=(tok_dir,)) as pool:
            res = pool.map(_render_line, jobs, chunksize=16)
    else:
        _init(tok_dir)
        res = [_render_line(j) for j in jobs]
    out: list[tuple] = []
    for ss, s in res:
        st["episodes"] += 1
        st["dropped_too_long"] += s["dropped_too_long"]
        st["joint_mismatch"] += s["joint_mismatch"]
        st["episode_mode" if s["mode"] == "episode" else "turn_mode_episodes"] += 1
        out += ss
    st["samples"] = len(out)
    st["target_tokens"] = sum(x[3] for x in out)
    st["total_tokens"] = sum(len(x[0]) for x in out)
    return out, st


def samples_sha256(samples: Sequence[tuple]) -> str:
    h = hashlib.sha256()
    for ids, lab, mode, n in samples:
        h.update(json.dumps([ids, lab, mode, n], separators=(",", ":")).encode())
    return h.hexdigest()


def build(data: str, tok_dir: str, out: str, max_len: int = 16384, procs: int = 1) -> dict:
    import numpy as np

    lines = Path(data).read_text().splitlines()
    samples, st = render_rows(lines, tok_dir, max_len, procs)
    lens = np.array([len(x[0]) for x in samples], dtype=np.int64)
    off = np.zeros(len(samples) + 1, dtype=np.int64)
    np.cumsum(lens, out=off[1:])
    ids = np.fromiter((t for x in samples for t in x[0]), dtype=np.int32, count=int(off[-1]))
    lab = np.fromiter((t for x in samples for t in x[1]), dtype=np.int32, count=int(off[-1]))
    meta = {"data": str(data), "data_md5": md5_file(data), "max_len": max_len, "tok_md5": tok_md5(tok_dir),
            "tokenizer": type(_TOK).__name__ if _TOK is not None else "pool", "data_stats": st, "sha256": samples_sha256(samples)}
    np.savez(out + ".npz", ids=ids, labels=lab, offsets=off, n_target=np.array([x[3] for x in samples], dtype=np.int32),
             mode=np.array([_MODE[x[2]] for x in samples], dtype=np.uint8))
    Path(out + ".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def load(prefix: str, data: str, tok_dir: Optional[str], max_len: int) -> tuple[list[Any], dict]:
    import numpy as np

    from telecom_boed.learn.render import Sample

    meta = json.loads(Path(prefix + ".meta.json").read_text())
    bad = []
    if meta["max_len"] != max_len:
        bad.append(f"max_len {meta['max_len']} != {max_len}")
    if md5_file(data) != meta["data_md5"]:
        bad.append(f"data md5 differs from {meta['data']}")
    if tok_dir is not None and tok_md5(tok_dir) != meta["tok_md5"]:
        bad.append(f"tokenizer files differ from the build ({tok_dir})")
    if bad:
        raise SystemExit("pretok mismatch: " + "; ".join(bad))
    z = np.load(prefix + ".npz")
    ids, lab, off, nt, md = z["ids"], z["labels"], z["offsets"], z["n_target"], z["mode"]
    inv = {v: k for k, v in _MODE.items()}
    samples = [Sample(input_ids=ids[off[i]:off[i + 1]].tolist(), labels=lab[off[i]:off[i + 1]].tolist(), mode=inv[int(md[i])],
                      n_target=int(nt[i])) for i in range(len(nt))]
    return samples, dict(meta["data_stats"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tok_dir", required=True)
    ap.add_argument("--out", default=None, help="output prefix; omit with --rows to only print the sha256 of the first rows")
    ap.add_argument("--max_len", type=int, default=16384)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--rows", type=int, default=None, help="parity check: render the first N rows and print their sha256")
    a = ap.parse_args(argv)
    if a.rows is not None:
        with open(a.data) as f:
            lines = [ln for _, ln in zip(range(a.rows), f)]
        s, st = render_rows(lines, a.tok_dir, a.max_len, a.procs)
        print(json.dumps({"rows": a.rows, "samples": len(s), "sha256": samples_sha256(s), "data_stats": st,
                          "tokenizer": type(_TOK).__name__ if _TOK is not None else "pool"}))
        return 0
    meta = build(a.data, a.tok_dir, a.out, a.max_len, a.procs)
    print(json.dumps({k: meta[k] for k in ("data_md5", "max_len", "tok_md5", "data_stats", "sha256")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
