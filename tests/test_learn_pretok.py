"""pretok: build -> load gives the same samples, in the same order, as sft_train.load_samples renders; mismatches are refused."""
import json
from pathlib import Path

import pytest

from telecom_boed.learn import build_sft as B
from telecom_boed.learn import pretok as P
from telecom_boed.learn import render as R
from telecom_boed.internals import prompts

FIX = Path(__file__).parent / "fixtures" / "S0"


@pytest.fixture(scope="module")
def tok_dir():
    d = R.find_tokenizer_dir("Qwen/Qwen3-8B")
    if d is None:
        pytest.skip("Qwen3-8B tokenizer files not found")
    return str(d)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    policy, tools = prompts.load_env_inputs()
    out, _ = B.build([str(FIX)], policy, tools, dev_ids=set())
    p = tmp_path_factory.mktemp("pt") / "rows.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in out))
    return str(p)


def _reference(data, tok_dir, max_len):
    tok = R.MiniTok(tok_dir)
    ref = []
    for line in Path(data).read_text().splitlines():
        r = json.loads(line)
        ss, _ = R.render_episode(tok, r["messages"], r["tools"], r["train_idx"], max_len=max_len)
        ref += [(x.input_ids, x.labels, x.mode, x.n_target) for x in ss if x.n_target > 0]
    return ref


@pytest.mark.parametrize("max_len,procs", [(16384, 1), (16384, 2), (2048, 2)])
def test_roundtrip_matches_render(data, tok_dir, tmp_path, monkeypatch, max_len, procs):
    monkeypatch.setattr(R, "load_tokenizer", lambda d, prefer_hf=True: R.MiniTok(d))
    pre = str(tmp_path / "pt")
    meta = P.build(data, tok_dir, pre, max_len=max_len, procs=procs)
    got, st = P.load(pre, data, tok_dir, max_len)
    ref = _reference(data, tok_dir, max_len)
    assert len(got) == len(ref) and (len(ref) > 0 or max_len < 16384)
    assert st["dropped_too_long"] >= (1 if not ref else 0)
    assert [(s.input_ids, s.labels, s.mode, s.n_target) for s in got] == ref
    assert meta["sha256"] == P.samples_sha256(ref)
    assert st["samples"] == len(ref) and st["target_tokens"] == sum(x[3] for x in ref)


def test_mismatch_refused(data, tok_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(R, "load_tokenizer", lambda d, prefer_hf=True: R.MiniTok(d))
    pre = str(tmp_path / "pt")
    P.build(data, tok_dir, pre, max_len=16384)
    with pytest.raises(SystemExit, match="max_len"):
        P.load(pre, data, tok_dir, 8192)
    other = tmp_path / "other.jsonl"
    other.write_text(Path(data).read_text() + "\n")
    with pytest.raises(SystemExit, match="data md5"):
        P.load(pre, str(other), tok_dir, 16384)
