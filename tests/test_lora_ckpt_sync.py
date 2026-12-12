"""[telecom_boed] learn/lora_ckpt_sync (adapter-only weight sync, split-trainer GRPO): CPU tests, no verl needed.
Checks: only lora_ tensors are selected, the peft_config rides first in the stream and decodes back, the byte count is exact, the
rollout-side patch passes peft_config + base_sync_done=True to the server adapter (and stays stock when there is no marker item)."""
import asyncio

import pytest

torch = pytest.importorskip("torch")
from telecom_boed.learn import lora_ckpt_sync as S  # noqa: E402

PEFT = {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": {"q_proj", "v_proj"}, "lora_dropout": 0.0}


def _model():
    g = torch.Generator().manual_seed(0)
    base = {f"model.layers.{i}.self_attn.q_proj.weight": torch.randn(64, 64, generator=g, dtype=torch.bfloat16) for i in range(4)}
    lora = {}
    for i in range(4):
        lora[f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_A.weight"] = torch.randn(4, 64, generator=g, dtype=torch.bfloat16)
        lora[f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_B.weight"] = torch.randn(64, 4, generator=g, dtype=torch.bfloat16)
    return base, lora


def test_adapter_stream_selects_only_lora_and_counts_bytes():
    base, lora = _model()
    allp = {**base, **lora}
    stats = {}
    items = list(S.adapter_stream(iter(allp.items()), PEFT, stats))
    assert items[0][0] == S.SENTINEL and items[0][1].dtype == torch.uint8
    names = [n for n, _ in items[1:]]
    assert names == list(lora) and all("lora_" in n for n in names)
    assert stats["n_tensors"] == 8
    assert stats["bytes"] == sum(t.nbytes for t in lora.values()) == 8 * 4 * 64 * 2
    assert stats["lora_B_abs"] == pytest.approx(sum(float(t.float().abs().sum()) for n, t in lora.items() if "lora_B" in n))
    full = {}
    list(S.counted_stream(iter(allp.items()), full))
    assert full["bytes"] == sum(t.nbytes for t in allp.values()) and full["n_tensors"] == 12
    assert stats["bytes"] < full["bytes"] / 4


def test_peft_config_roundtrip():
    t = S.encode_peft_config(PEFT)
    out = S.decode_peft_config(t)
    assert out["r"] == 4 and out["lora_alpha"] == 8 and out["target_modules"] == ["q_proj", "v_proj"] and out["peft_type"] == "LORA"


def test_sync_line_format():
    line = S.format_sync_line("adapter", {"bytes": 123, "n_tensors": 4, "lora_B_abs": 1.5}, 0.25)
    assert line.startswith("[s5sync] mode=adapter bytes=123 seconds=0.250 n_tensors=4")


async def _agen(items):
    for it in items:
        yield it


class _Adapter:
    def __init__(self):
        self.calls = []
        self.replica_rank = 0
        self.rollout_rank = 0

    async def update_weights(self, weights, global_steps=None, wire_format="named_tensors", **kw):
        got = [(n, t) async for n, t in weights]
        self.calls.append({"names": [n for n, _ in got], "kw": kw, "step": global_steps, "wire": wire_format})


def _fake_module(stream_items):
    class CE:
        def receive_weights(self, global_steps=None):
            return _agen(stream_items)

    class CheckpointEngineWorker:
        async def update_weights(self, global_steps=None):  # stock body is irrelevant: the patch replaces it
            raise AssertionError("stock method must not run")

    CheckpointEngineWorker.update_weights._attr = "kept"  # stands in for verl's @register attributes
    mod = type("M", (), {})()
    mod.CheckpointEngineWorker = CheckpointEngineWorker
    w = CheckpointEngineWorker()
    w.checkpoint_engine = CE()
    w.server_adapter = _Adapter()
    return mod, w


def test_patch_forwards_peft_config_and_strips_marker():
    base, lora = _model()
    items = list(S.adapter_stream(iter(lora.items()), PEFT, {}))
    mod, w = _fake_module(items)
    assert S.patch_checkpoint_worker(mod) is True and S.patch_checkpoint_worker(mod) is False
    assert mod.CheckpointEngineWorker.update_weights._attr == "kept"
    asyncio.run(mod.CheckpointEngineWorker.update_weights(w, global_steps=3))
    (c,) = w.server_adapter.calls
    assert c["names"] == list(lora) and c["step"] == 3
    assert c["kw"]["base_sync_done"] is True and c["kw"]["peft_config"]["r"] == 4


def test_patch_without_marker_is_stock_stream():
    base, _ = _model()
    mod, w = _fake_module(list(base.items()))
    S.patch_checkpoint_worker(mod)
    asyncio.run(mod.CheckpointEngineWorker.update_weights(w, global_steps=1))
    (c,) = w.server_adapter.calls
    assert c["names"] == list(base) and c["kw"] == {}
