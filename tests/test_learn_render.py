"""[telecom_boed] S0 C5 + C6 tests: SFT row building from run dirs and the Qwen3 non-thinking rendering gate (CPU only).

The render gate needs the Qwen3-8B tokenizer files (tokenizer.json + tokenizer_config.json) from a local HF cache; without them it skips.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from telecom_boed.internals import prompts
from telecom_boed.learn import build_sft as B
from telecom_boed.learn import render as R
from telecom_boed.learn.guess import GUESS_INSTRUCTION, format_guess, split_guess

FIX = Path(__file__).parent / "fixtures" / "S0"


@pytest.fixture(scope="module")
def env_inputs():
    return prompts.load_env_inputs()


@pytest.fixture(scope="module")
def rows(env_inputs):
    policy, tools = env_inputs
    out, stats = B.build([str(FIX)], policy, tools, dev_ids=set())
    return out, stats


@pytest.fixture(scope="module")
def tok():
    d = R.find_tokenizer_dir("Qwen/Qwen3-8B")
    if d is None:
        pytest.skip("Qwen3-8B tokenizer files not found in HF_HOME / HF_HUB_CACHE / known node caches")
    return R.MiniTok(d)


# --------------------------------------------------------------------------- C5
def test_build_rows(rows, env_inputs):
    out, stats = rows
    policy, tools = env_inputs
    assert stats["episodes_seen"] == 2 and stats["episodes_kept"] == 2 and stats["match_rate"] == 1.0
    assert all(v == 0 for v in stats["dropped_by_reason"].values())
    assert stats["kept_by_intent"] == {"mobile_data_issue": 2}
    r = out[0]
    msgs = r["messages"]
    assert msgs[0]["role"] == "system" and GUESS_INSTRUCTION in msgs[0]["content"] and len(r["tools"]) == 13
    assert msgs[1]["role"] == "assistant" and msgs[1]["content"] == "Hi! How can I help you today?" and 1 not in r["train_idx"]  # greeting untrained
    sim = json.loads((FIX / "results.json").read_text())["simulations"][0]
    n_turns = sum(1 for m in sim["messages"] if m["role"] == "assistant") - 1
    assert len(r["train_idx"]) == n_turns == stats["trained_turns"] - len(out[1]["train_idx"])
    for i in r["train_idx"]:
        m = msgs[i]
        assert m["role"] == "assistant"
        g, rest = split_guess(m["content"])
        assert g and m["content"].startswith("<guess>")
        if m.get("tool_calls"):
            assert rest == "" and isinstance(m["tool_calls"][0]["function"]["arguments"], dict)  # pure tool call: guess only; args as dict
    first_text = next(msgs[i] for i in r["train_idx"] if not msgs[i].get("tool_calls"))
    assert first_text["content"].count("\n") >= 1 and first_text["content"].startswith("<guess>")


def test_build_drops(env_inputs):
    policy, tools = env_inputs
    sims = json.loads((FIX / "results.json").read_text())["simulations"]
    side = [json.loads(x) for x in open(FIX / "sidecar.jsonl")]
    match, _ = B.match_all(sims, side)
    s0 = copy.deepcopy(sims[0])
    recs = match[s0["id"]]
    ok, why = B.episode_rows(s0, recs, policy, tools, set())
    assert why is None and ok
    assert B.episode_rows(s0, recs, policy, tools, {s0["task_id"]})[1] == "dev_task"
    assert B.episode_rows(s0, None, policy, tools, set())[1] == "unmatched"
    bad = copy.deepcopy(s0)
    bad["reward_info"]["reward"] = 0.0
    assert B.episode_rows(bad, recs, policy, tools, set())[1] == "reward_not_1"
    err = copy.deepcopy(s0)
    next(m for m in err["messages"] if m["role"] == "tool")["error"] = True
    assert B.episode_rows(err, recs, policy, tools, set())[1] == "tool_error"
    nofm = copy.deepcopy(recs)
    del nofm[2]["parse"]["belief"]["fault_marginals"]
    assert B.episode_rows(s0, nofm, policy, tools, set())[1] == "missing_marginals"
    tst = copy.deepcopy(s0)
    from telecom_boed import paths
    test_id = json.loads(paths.telecom_catalog_paths()[1].read_text())["test"][0]
    tst["task_id"] = test_id
    assert B.episode_rows(tst, recs, policy, tools, set())[1] == "not_train_safe"


# --------------------------------------------------------------------------- C6
def dec(tok, ids):
    return (tok._tok if isinstance(tok, R.MiniTok) else tok).decode(ids, skip_special_tokens=False)


def test_render_gate(tok, rows):
    out, _ = rows
    for r in out:
        assert R.check_context_parity(tok, r["messages"], r["tools"], r["train_idx"]) == []
        (s,), st = R.render_episode(tok, r["messages"], r["tools"], r["train_idx"])
        assert st["mode"] == "episode" and st["joint_mismatch"] == 0 and s.mode == "episode"
        assert len(s.input_ids) == len(s.labels) and s.n_target == sum(1 for x in s.labels if x != -100) > 0
        # labelled spans = exactly T_k of every decision, each ending in <|im_end|>\n and starting with the guess
        spans, cur = [], []
        for t, l in zip(s.input_ids, s.labels):
            if l != -100:
                assert l == t
                cur.append(t)
            elif cur:
                spans.append(cur)
                cur = []
        if cur:
            spans.append(cur)
        assert len(spans) == len(r["train_idx"])
        for sp in spans:
            txt = dec(tok, sp)
            assert txt.startswith("<guess>") and txt.endswith("<|im_end|>\n") and "<think>" not in txt
        # inference prompt of decision 1 is a prefix of the training sequence; ends with the non-thinking generation prefix
        p1 = R.encode(tok, R.render(tok, r["messages"][: r["train_idx"][0]], r["tools"], True))
        assert s.input_ids[: len(p1)] == p1 and R.encode(tok, R.GEN) == p1[-len(R.encode(tok, R.GEN)):]


def test_render_max_len_and_fallback(tok, rows, monkeypatch):
    r = rows[0][0]
    ss, st = R.render_episode(tok, r["messages"], r["tools"], r["train_idx"], max_len=100)
    assert ss == [] and st["dropped_too_long"] == 1
    def boom(*a, **k):
        raise AssertionError("forced")
    monkeypatch.setattr(R, "decision_pieces", boom)
    ss, st = R.render_episode(tok, r["messages"], r["tools"], r["train_idx"])
    assert st["mode"] == "turns" and st["fallback_reason"] == "forced" and len(ss) == len(r["train_idx"])
    assert all(x.mode == "turns" and x.n_target > 0 for x in ss)


def test_minitok_matches_hf_template(tok, rows):
    tr = pytest.importorskip("transformers")
    hf = tr.AutoTokenizer.from_pretrained(str(R.find_tokenizer_dir("Qwen/Qwen3-8B")))
    r = rows[0][0]
    for i in r["train_idx"][:6]:
        for gen, upto in ((True, i), (False, i + 1)):
            a = R.render(tok, r["messages"][:upto], r["tools"], gen)
            b = R.render(hf, r["messages"][:upto], r["tools"], gen)
            assert a == b
            assert R.encode(tok, a) == R.encode(hf, b)
