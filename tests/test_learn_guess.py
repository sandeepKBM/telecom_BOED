"""[telecom_boed] S0 C2 tests: guess format / parse / scoring, fault vocabulary, split + run-config invariants (CPU only, no tau2 runtime needed)."""
from __future__ import annotations

import json

import pytest

from telecom_boed import paths
from telecom_boed.env.hypotheses import load_catalog
from telecom_boed.learn import guess as G
from telecom_boed.learn import splits as S
from telecom_boed.tau2_ext import register
from telecom_boed.testing.leakage_scan import parse_task_id


def test_fault_names_equal_catalog_and_instruction_lists_them():
    cat = sorted({f for h in load_catalog() for f in h.key[1]})
    assert list(G.FAULT_NAMES) == cat
    assert all(f in G.GUESS_INSTRUCTION for f in cat)
    assert G.policy_with_guess("POLICY").startswith("POLICY") and G.policy_with_guess("POLICY").endswith(G.GUESS_INSTRUCTION)


def test_format_guess():
    m = {"b": 0.5, "a": 0.5, "c": 0.049, "d": 0.05, "e": 0.9312}
    assert G.format_guess(m) == "<guess>e 0.93; a 0.50; b 0.50; d 0.05</guess>"
    assert G.format_guess({"a": 0.01}) == "<guess>none</guess>" and G.format_guess({}) == "<guess>none</guess>" and G.format_guess(None) == "<guess>none</guess>"
    many = {f"f{i:02d}": 0.5 for i in range(15)}
    assert G.format_guess(many).count(";") == 9  # max_n = 10
    assert G.format_guess({"a": 0.2, "b": 0.9}, thr=0.5) == "<guess>b 0.90</guess>"


def test_split_guess_roundtrip_and_robustness():
    txt = G.format_guess({"airplane_mode_on": 0.93, "data_mode_off": 0.2}) + "\nCould you check Airplane Mode?"
    g, rest = G.split_guess(txt)
    assert g == {"airplane_mode_on": 0.93, "data_mode_off": 0.2} and rest == "Could you check Airplane Mode?"
    assert G.split_guess("<guess>none</guess>") == ({}, "")
    g, rest = G.split_guess("  <guess>\n a 0.5 ;\n b 0.25 \n</guess>  hello ")
    assert g == {"a": 0.5, "b": 0.25} and rest == "hello"
    assert G.split_guess("hi there") == (None, "hi there") and G.split_guess(None) == (None, "")
    for bad in ("<guess>garbage words</guess>", "<guess>a 1.5</guess>", "<guess>a</guess>", "<guess></guess>", "<guess>a 0.5; b</guess>"):
        g, rest = G.split_guess(bad + " ok")
        assert g is None and rest == "ok", bad
    assert G.split_guess("<guess>a 0.5")[0] is None  # unclosed: no block, text kept
    assert G.split_guess("<guess>a 0.5")[1] == "<guess>a 0.5"
    g, rest = G.split_guess("<guess>a 0.5</guess> x <guess>b 0.5</guess>")  # first block only
    assert g == {"a": 0.5} and rest == "x <guess>b 0.5</guess>"


def test_scoring():
    vocab = ["a", "b", "c", "d"]
    assert G.brier({"a": 1.0, "b": 1.0}, ["a", "b"], vocab) == 0.0
    assert G.brier({}, ["a", "b"], vocab) == pytest.approx(0.5)
    assert G.brier({"a": 0.5}, ["a"], vocab) == pytest.approx(0.25 / 4)
    assert G.brier(None, ["a"], vocab) is None
    assert G.mae_vs_filter({"a": 0.5}, {"a": 0.5, "b": 0.5}) == pytest.approx(0.25)
    assert G.mae_vs_filter(None, {"a": 1.0}) is None and G.mae_vs_filter({"a": 1.0}, None) is None
    assert G.set_match({"a": 0.9, "b": 0.1}, ["a"]) is True
    assert G.set_match({"a": 0.9, "b": 0.5}, ["a"]) is False and G.set_match(None, ["a"]) is None
    assert G.set_match({"a": 0.49}, ["a"], thr=0.4) is True


# --------------------------------------------------------------------------- splits + configs
@pytest.fixture(scope="module")
def sp():
    return S.build_splits()


def test_splits_sizes_and_reproducible(sp):
    c = sp["counts"]
    assert (c["train74"], c["dev20"], c["train54"]) == (74, 20, 54)
    assert sp == S.build_splits()
    saved = S.load_splits()
    assert saved == sp, "configs/splits/sft_v1.json differs from build_splits() (splits are immutable: add a new name)"
    print("SPLIT SIZES", c)


def test_splits_invariants(sp):
    _, split_p = paths.telecom_catalog_paths()
    s = json.loads(split_p.read_text())
    test40, train74 = set(s["test"]), set(s["train"])
    dev, tr, pool = set(sp["dev20"]), set(sp["train54"]), set(sp["pool"])
    assert dev | tr == train74 and not dev & tr and len(sp["pool"]) == len(pool)
    assert not (pool & train74) and not ((dev | tr | pool) & test40)
    assert register.train_safe(sp["dev20"] + sp["train54"] + sp["pool"])
    dev_fs = {parse_task_id(t)[1] for t in dev}
    assert all(parse_task_id(t)[1] not in dev_fs for t in pool)
    test_fs = {parse_task_id(t)[1] for t in test40}
    assert all(parse_task_id(t)[1] not in test_fs for t in pool)
    by = sp["counts"]["pool_by_intent"]
    assert by["service_issue"] <= 150 and by["mobile_data_issue"] <= 350 and by["mms_issue"] <= 350


@pytest.mark.parametrize("name,n_ids,agent,trials", [
    ("s1_teacher_smoke_train5", 5, "boed-script", 1), ("s1_teacher_train54x4", 54, "boed-script", 4), ("s1_teacher_pool", None, "boed-script", 1),
    ("s3_teacher_dev20", 20, "boed-script", 2), ("s3_base_guess_dev20", 20, "boed-guess", 2), ("s3_sft_guess_dev20", 20, "boed-guess", 2)])
def test_run_configs(sp, name, n_ids, agent, trials):
    spec, _ = register.load_run_config(S.RUNS_DIR / f"{name}.yaml")
    assert spec.agent == agent and spec.num_trials == trials and spec.eval_final is False and spec.split == "full"
    ids = list(spec.task_ids)
    assert len(ids) == (n_ids or len(sp["pool"])) and len(set(ids)) == len(ids)
    assert register.train_safe(ids)
    dev = set(sp["dev20"])
    if name.startswith("s1_"):
        assert not set(ids) & dev and not {parse_task_id(t)[1] for t in ids if t in set(sp["pool"])} & {parse_task_id(t)[1] for t in dev}
        assert set(ids) <= set(sp["train54"]) | set(sp["pool"])
    else:
        assert set(ids) == dev
    assert spec.llm.temperature == 0.0 and spec.llm.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
    if name in ("s1_teacher_train54x4", "s1_teacher_pool"):
        assert spec.max_concurrency == 8
    if agent == "boed-script":
        assert spec.agent_kwargs == {"scorer": "reach", "time_budget_ms": 2000} and spec.boed_config == "configs/boed_v2_tmpl_rollout.yaml"
    if name == "s3_base_guess_dev20":
        assert spec.llm.model == "hosted_vllm/Qwen/Qwen3-8B" and spec.user_llm is None
    if name == "s3_sft_guess_dev20":
        assert spec.llm.model == "hosted_vllm/sft" and spec.user_llm.model == "hosted_vllm/Qwen/Qwen3-8B"
