"""[telecom_boed] shim vllm031_v11: dynamic sampling when AgentLoopManager.generate_sequences is awaited inside a running event loop
(verl one-step trainer) and unchanged behaviour when it is called synchronously (legacy trainer). Uses a fake manager with the same
auto_await shape as verl.utils.ray_utils.auto_await and a small DataProto stand-in, so it runs without verl."""
import asyncio
import functools
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
from telecom_boed.learn import grpo_sampling as G  # noqa: E402

SHIM = Path(__file__).resolve().parents[1] / "shims" / "vllm031_v11" / "sitecustomize.py"
L = 6


def _row(tid):
    return {"data_source": "telecom_boed/tau2_telecom", "prompt": [{"role": "user", "content": tid}],
            "reward_model": {"style": "rule", "ground_truth": tid}, "extra_info": {"index": 0, "split": "train", "task_id": tid}}


FLAT = ["[mobile_data_issue]a|b[PERSONA:Easy]", "[service_issue]a|b[PERSONA:Easy]"]
GOOD = ["[mobile_data_issue]a|b|c|d[PERSONA:Easy]", "[service_issue]a|b|c|d[PERSONA:Hard]"]


class FBatch:
    def __init__(self, d):
        self.d = d

    def keys(self):
        return self.d.keys()

    def __getitem__(self, k):
        return self.d[k]

    def __setitem__(self, idx, val):
        for k in val.keys():
            self.d[k][idx] = val[k]


class FProto:
    def __init__(self, tensors, non_tensors, meta=None):
        self.batch, self.non_tensor_batch, self.meta_info = FBatch(tensors), non_tensors, meta or {}

    def __len__(self):
        return len(next(iter(self.batch.d.values())))

    def select_idxs(self, idx):
        return FProto({k: v[torch.tensor(idx)] for k, v in self.batch.d.items()},
                      {k: v[np.array(idx)] for k, v in self.non_tensor_batch.items()}, dict(self.meta_info))


def _auto_await(func):  # same contract as verl.utils.ray_utils.auto_await for these two cases
    @functools.wraps(func)
    def wrapper(*a, **k):
        coro = func(*a, **k)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        return coro
    return wrapper


def _prompts(n=4):
    tasks = [t for t in FLAT for _ in range(n)]
    mk = lambda objs: np.array(objs, dtype=object)  # noqa: E731
    return FProto({"dummy": torch.zeros(len(tasks), 1)},
                  {"uid": mk([f"u{i // n}" for i in range(len(tasks))]), "extra_info": mk([_row(t)["extra_info"] for t in tasks]),
                   "raw_prompt": mk([_row(t)["prompt"] for t in tasks]), "reward_model": mk([_row(t)["reward_model"] for t in tasks]),
                   "data_source": mk([_row(t)["data_source"] for t in tasks])})


def _install(monkeypatch, tmp_path):
    pool = tmp_path / "pool.jsonl"
    pool.write_text("\n".join(json.dumps(_row(t)) for t in FLAT + GOOD))
    monkeypatch.setenv("S5_DYN_SAMPLE", "1")
    monkeypatch.setenv("S5_DYN_POOL", str(pool))
    monkeypatch.setenv("S5_DYN_ROUNDS", "2")
    monkeypatch.delenv("S5_ADAPTER_SYNC", raising=False)
    spec = importlib.util.spec_from_file_location("s5_shim_v11_test", SHIM)
    shim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shim)
    calls = []

    class AgentLoopManager:
        @_auto_await
        async def generate_sequences(self, prompts):
            await asyncio.sleep(0)
            calls.append(len(prompts))
            tids = [e["task_id"] for e in prompts.non_tensor_batch["extra_info"]]
            sc = torch.zeros(len(prompts), L)
            for i, t in enumerate(tids):
                sc[i, -1] = float(i % 2) if t in GOOD else 0.0
            nt = {k: v.copy() for k, v in prompts.non_tensor_batch.items()}
            return FProto({"rm_scores": sc, "responses": torch.ones(len(prompts), L, dtype=torch.long)}, nt, {"timing": {}})

    mod = types.ModuleType("fake_agent_loop")
    mod.AgentLoopManager = AgentLoopManager
    shim._patch_agent_loop(mod)
    return mod.AgentLoopManager, calls


def _check(out, prompts):
    scores = out.batch["rm_scores"].sum(-1).tolist()
    uids = list(prompts.non_tensor_batch["uid"])
    assert G.flat_groups(uids, scores) == []  # both flat groups were replaced by mixed ones
    assert set(out.non_tensor_batch["s5_task_id"]) == set(GOOD)
    assert out.meta_info["timing"]["s5dyn_replaced"] == 2.0


def test_sync_path_unchanged(monkeypatch, tmp_path):
    M, calls = _install(monkeypatch, tmp_path)
    p = _prompts()
    out = M().generate_sequences(p)  # no running loop: plain return value, as in v10
    assert not asyncio.iscoroutine(out)
    _check(out, p)
    assert calls[0] == 8 and len(calls) == 2


def test_awaited_path_runs_dyn_sampling(monkeypatch, tmp_path, capsys):
    M, calls = _install(monkeypatch, tmp_path)
    p = _prompts()

    async def main():
        r = M().generate_sequences(p)  # inside a running loop, as verl's OneStepOffRayTrainer awaits it
        assert asyncio.iscoroutine(r)
        return await r

    out = asyncio.run(main())
    _check(out, p)
    err = capsys.readouterr().err
    assert "[s5dyn]" in err and "skipped" not in err
    assert calls[0] == 8 and len(calls) == 2


def test_dyn_off_without_env(monkeypatch):
    monkeypatch.delenv("S5_DYN_SAMPLE", raising=False)
    spec = importlib.util.spec_from_file_location("s5_shim_v11_test_off", SHIM)
    shim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shim)
    assert shim._AGENT_LOOP not in shim._TARGETS and shim._CKPT_BASE not in shim._TARGETS
