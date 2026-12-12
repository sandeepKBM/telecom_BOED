"""[telecom_boed] S6 shards and data-run configs (learn/splits.py). CPU only."""
from __future__ import annotations

import json
from collections import Counter

import pytest
import yaml

from telecom_boed.learn import splits as S
from telecom_boed.tau2_ext import register
from telecom_boed.tau2_ext.personas import PERSONAS


@pytest.fixture(scope="module")
def sp():
    return S.load_splits()


def test_shards_disjoint_cover_balanced(sp):
    ids = sp["train54"] + sp["pool"]
    parts = S.shard_ids(ids, 4)
    flat = [t for p in parts for t in p]
    assert sorted(flat) == sorted(ids) and len(flat) == len(set(flat))
    for intent in ("mms_issue", "mobile_data_issue", "service_issue"):
        counts = [sum(S.intent_of(t) == intent for t in p) for p in parts]
        assert max(counts) - min(counts) <= 1
    assert S.shard_ids(ids, 4) == parts  # deterministic
    with pytest.raises(ValueError):
        S.shard_ids(ids, 0)


def test_task_sets_exclude_dev_and_mms(sp):
    ts = S.s6_task_sets(sp)
    dev = set(sp["dev20"])
    assert not dev & set(ts["nonmms"]) and not dev & set(ts["star"])
    assert all(S.intent_of(t) != "mms_issue" for t in ts["nonmms"])
    assert len(ts["nonmms"]) == len(set(ts["nonmms"]))


def test_s6_configs_parse_and_shards_partition(sp):
    cfgs = S.s6_run_configs(sp, shards=4)
    assert len(cfgs) == (1 + len(PERSONAS) + 1) * 4
    by_src: dict[str, list[str]] = {}
    for name, text in cfgs.items():
        spec = register.parse_run_config(yaml.safe_load(text), name)  # launcher guards: no test-40 ids, oracle rules
        raw = yaml.safe_load(text)
        assert raw["name"] == name and raw["user_llm"]["temperature"] == S.S6_USER_TEMP and raw["eval_final"] is False
        by_src.setdefault(name.rsplit("_s", 1)[0], []).extend(spec.task_ids)
    ts = S.s6_task_sets(sp)
    assert sorted(by_src["s6a_teacher_t07x4"]) == ts["nonmms"]
    assert sorted(by_src["s6e_star_sft_t07x4"]) == ts["star"]
    for p in PERSONAS:
        assert sorted(by_src[f"s6b_teacher_{p}"]) == ts["nonmms"]
    a0 = yaml.safe_load(cfgs["s6a_teacher_t07x4_s0of4"])
    assert a0["boed_config"] == S.S6_BOED and a0["agent"] == "boed-script" and a0["llm"]["temperature"] == 0.0
    e0 = yaml.safe_load(cfgs["s6e_star_sft_t07x4_s0of4"])
    assert e0["agent"] == "boed-guess" and e0["llm"]["model"] == "hosted_vllm/sft" and e0["llm"]["temperature"] == 0.7
    assert Counter(yaml.safe_load(cfgs[f"s6b_teacher_{PERSONAS[0]}_s0of4"])["user"] for _ in [0])  # persona user set


def test_s6_mms_configs_train_safe_and_disjoint_from_used():
    import yaml
    from telecom_boed.tau2_ext import register as R
    sp = S.load_splits()
    mms = S.s6_unused_mms(sp)
    _, split_p = S.paths.telecom_catalog_paths()
    spl = json.loads(split_p.read_text())
    bad_f = {S._faults(t) for t in spl["test"]} | {S._faults(t) for t in sp["dev20"]}
    assert mms and all(S.intent_of(t) == "mms_issue" for t in mms)
    assert not set(mms) & (set(spl["test"]) | set(spl["train"]) | set(sp["pool"]) | set(sp["train54"]))
    assert not any(S._faults(t) in bad_f for t in mms)
    cfgs = {k: yaml.safe_load(v) for k, v in S.s6_mms_configs(sp).items()}
    c = [t for k, y in sorted(cfgs.items()) if k.startswith("s6c_") for t in y["task_ids"]]
    f1 = [t for k, y in sorted(cfgs.items()) if k.startswith("s6f1_") for t in y["task_ids"]]
    assert sorted(c) == mms and len(f1) == len(set(f1)) == min(S.S6_F1_N, len(mms)) and set(f1) <= set(mms)
    for y in cfgs.values():
        assert y["eval_final"] is False and y["user_llm"]["temperature"] == S.S6_USER_TEMP
        R.check_oracle_allowed(y["agent"], y["split"], False, y["task_ids"])
