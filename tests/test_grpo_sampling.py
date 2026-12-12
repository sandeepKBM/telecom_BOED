"""[telecom_boed] learn/grpo_sampling: region sampler, flat-group detection, and dyn_generate on verl's DataProto (splice + the
trainer's batch.union contract). The DataProto test is skipped where verl is not importable."""
import pytest

from telecom_boed.learn import grpo_sampling as G


def _row(tid):
    return {"data_source": "telecom_boed/tau2_telecom", "prompt": [{"role": "user", "content": tid}],
            "reward_model": {"style": "rule", "ground_truth": tid}, "extra_info": {"index": 0, "split": "train", "task_id": tid}}


POOL = [_row(t) for t in ("[mobile_data_issue]a|b[PERSONA:Easy]", "[mobile_data_issue]a|b|c|d[PERSONA:Easy]",
                          "[mobile_data_issue]a|b|c|d|e|f[PERSONA:Hard]", "[service_issue]a|b[PERSONA:Easy]",
                          "[service_issue]a|b|c|d[PERSONA:Hard]", "[mms_issue]a|b|c[PERSONA:Easy]")]


def test_region_of():
    assert G.region_of("[mobile_data_issue]a|b|c[PERSONA:Easy]") == ("mobile_data_issue", "<=3")
    assert G.region_of("[service_issue]a|b|c|d|e[PERSONA:Easy]") == ("service_issue", "4-5")
    assert G.region_of("[mobile_data_issue]a|b|c|d|e|f[PERSONA:Hard]") == ("mobile_data_issue", ">=6")


def test_flat_groups():
    assert G.flat_groups(["u", "u", "v", "v", "w", "w"], [1, 1, 0, 1, 0, 0]) == [("u", [0, 1]), ("w", [4, 5])]


def test_sampler_in_band_first_and_round_robin():
    s = G.RegionSampler(POOL, seed=1)
    ids = [r["extra_info"]["task_id"] for r in POOL]
    for t in ids[:3]:
        s.update(t, 1.0)  # out of band (p = 1)
    got = [r["extra_info"]["task_id"] for r in s.pick(3)]
    assert set(got) == set(ids[3:])  # the 3 unseen (p = 0.5, in band) tasks first, all different regions
    assert len({G.region_of(t) for t in got}) == 3
    rest = [r["extra_info"]["task_id"] for r in s.pick(10, exclude=set(got))]
    assert set(rest) == set(ids[:3])  # then the out-of-band ones; never more than the pool


def test_sampler_ema():
    s = G.RegionSampler(POOL, ema=0.5)
    t = POOL[0]["extra_info"]["task_id"]
    s.update(t, 1.0)
    s.update(t, 0.0)
    assert s.pass_rate(t) == pytest.approx(0.5)


def test_dyn_generate_with_dataproto():
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("verl.protocol")
    from verl.protocol import DataProto

    N, L = 4, 6
    tasks = ["[mobile_data_issue]a|b[PERSONA:Easy]", "[service_issue]a|b[PERSONA:Easy]"]  # both flat in round 1
    good = {"[mobile_data_issue]a|b|c|d[PERSONA:Easy]", "[service_issue]a|b|c|d[PERSONA:Hard]"}  # mixed rewards

    def mk(objs):
        return np.array(objs, dtype=object)

    rows = [t for t in tasks for _ in range(N)]
    uids = [f"u{i // N}" for i in range(len(rows))]
    prompts = DataProto.from_dict(tensors={"dummy": torch.zeros(len(rows), 1)},
                                  non_tensors={"uid": mk(uids), "extra_info": mk([_row(t)["extra_info"] for t in rows]),
                                               "raw_prompt": mk([_row(t)["prompt"] for t in rows]),
                                               "reward_model": mk([_row(t)["reward_model"] for t in rows]),
                                               "data_source": mk([_row(t)["data_source"] for t in rows])})
    trainer_nt = {k: prompts.non_tensor_batch[k].copy() for k in G.TRAINER_KEYS}
    calls = []

    def gen(p):
        calls.append(len(p))
        tids = [e["task_id"] for e in p.non_tensor_batch["extra_info"]]
        sc = torch.zeros(len(p), L)
        for i, t in enumerate(tids):
            sc[i, -1] = float(i % 2) if t in good else 0.0
        nt = {k: v.copy() for k, v in p.non_tensor_batch.items()}
        nt["tau2_reward"] = sc[:, -1].numpy().astype(object)
        return DataProto.from_dict(tensors={"rm_scores": sc, "responses": torch.ones(len(p), L, dtype=torch.long)}, non_tensors=nt)

    s = G.RegionSampler(POOL + [_row(t) for t in tasks], seed=0)
    for t in POOL:
        if t["extra_info"]["task_id"] not in good:
            s.update(t["extra_info"]["task_id"], 0.0)  # push the non-good pool tasks out of band
    out = G.dyn_generate(gen, prompts, s, max_rounds=2, n_div=2, log=lambda m: None)
    assert calls[0] == 8 and len(out) == 8
    scores = out.batch["rm_scores"].sum(-1).tolist()
    assert G.flat_groups(uids, scores) == []  # both groups now mixed
    assert set(out.non_tensor_batch["s5_task_id"]) == good
    for k in G.TRAINER_KEYS:  # restored, so the trainer's batch.union() accepts the output
        assert all(a == b for a, b in zip(out.non_tensor_batch[k], trainer_nt[k]))
    trainer = DataProto.from_dict(tensors={"dummy2": torch.zeros(8, 1)}, non_tensors=trainer_nt)
    trainer.union(out)
    assert out.meta_info["timing"]["s5dyn_replaced"] == 2.0 and out.meta_info["timing"]["s5dyn_flat_final"] == 0.0
