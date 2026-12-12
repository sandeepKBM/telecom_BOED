"""[telecom_boed] lora_ckpt_sync_v2: CPU tests. fp8 round trip (error bound, byte count, scale handling), v1-identical native stream,
rx-side dequantization through the patched worker, every-k schedule and the manager's skip path."""
import asyncio
import types

import pytest

torch = pytest.importorskip("torch")
from telecom_boed.learn import lora_ckpt_sync as S  # noqa: E402
from telecom_boed.learn import lora_ckpt_sync_v2 as V  # noqa: E402

PEFT = {"r": 4, "lora_alpha": 8, "target_modules": ["q_proj"]}


def _params():
    g = torch.Generator().manual_seed(0)
    return {
        "base.q_proj.weight": torch.randn(8, 8, generator=g, dtype=torch.bfloat16),
        "base.q_proj.lora_A.default.weight": torch.randn(4, 64, generator=g).to(torch.bfloat16),
        "base.q_proj.lora_B.default.weight": (torch.randn(64, 4, generator=g) * 1e-3).to(torch.bfloat16),
        "base.v_proj.lora_B.default.weight": torch.zeros(64, 4, dtype=torch.bfloat16),  # all-zero tensor: scale must not divide by 0
    }


def test_quantize_roundtrip_error_bound():
    t = (torch.randn(256, 64, generator=torch.Generator().manual_seed(1)) * 0.02).to(torch.bfloat16)
    q, scale, err = V.quantize_fp8(t)
    assert q.dtype == torch.float8_e4m3fn and q.nbytes == t.numel() and scale.dtype == torch.float32
    back = V.dequantize_fp8(q, scale, torch.bfloat16)
    amax = float(t.float().abs().max())
    real = float((back.float() - t.float()).abs().max())
    assert err <= 0.0625 * amax                       # e4m3: <= 2^-4 relative to amax at the worst spacing
    assert real <= 0.07 * amax                        # incl. the bf16 rounding of the dequantized value
    assert abs(real - err) <= 0.01 * amax             # logged error ~ real error


def test_zero_and_empty_tensor():
    q, s, e = V.quantize_fp8(torch.zeros(4, 4, dtype=torch.bfloat16))
    assert e == 0.0 and float(s) == 1.0 and float(V.dequantize_fp8(q, s, torch.bfloat16).abs().sum()) == 0.0


def test_fp8_stream_bytes_and_marker():
    stats = {}
    items = list(V.adapter_stream_v2(iter(_params().items()), PEFT, stats, dtype="fp8"))
    assert items[0][0] == S.SENTINEL
    cfg = S.decode_peft_config(items[0][1])
    assert cfg[V.WIRE_KEY] == {"dtype": "fp8_e4m3fn", "orig": "bfloat16"} and cfg["r"] == 4
    names = [n for n, _ in items[1:]]
    assert all("lora_" in n.replace(V.SCALE_SUFFIX, "") for n in names) and len(names) == 6   # 3 LoRA tensors x (scale + tensor)
    for i in range(0, 6, 2):                                                                  # scale precedes its tensor
        assert names[i] == names[i + 1] + V.SCALE_SUFFIX
    n_el = sum(t.numel() for n, t in _params().items() if "lora_" in n)
    assert stats["n_tensors"] == 3 and stats["bytes_native"] == 2 * n_el
    assert stats["bytes"] == n_el + 3 * 4             # 1 byte per element + one float32 scale per tensor
    assert stats["bytes"] < 0.52 * stats["bytes_native"]
    assert 0.0 < stats["fp8_max_abs_err"] and stats["wire"] == "fp8"


def test_native_stream_identical_to_v1():
    s1, s2 = {}, {}
    a = list(S.adapter_stream(iter(_params().items()), PEFT, s1))
    b = list(V.adapter_stream_v2(iter(_params().items()), PEFT, s2, dtype="native"))
    assert [n for n, _ in a] == [n for n, _ in b]
    assert all(torch.equal(x[1], y[1]) for x, y in zip(a, b))
    assert s1["bytes"] == s2["bytes"] == s2["bytes_native"] and s2["wire"] == "native"


def test_sync_line_v1_regex_still_matches_and_fields():
    import re
    st = {}
    list(V.adapter_stream_v2(iter(_params().items()), PEFT, st, dtype="fp8"))
    line = V.format_sync_line_v2("adapter", st, 0.5, 3)
    assert re.search(r"\[s5sync\] mode=(\w+) bytes=(\d+) seconds=([0-9.]+) n_tensors=(\d+) lora_B_abs=(\S+) abs_sum=(\S+) step=(\S+)", line)
    assert "wire=fp8" in line and "fp8_max_abs_err=" in line and f"bytes_native={st['bytes_native']}" in line
    st2 = {}
    list(V.adapter_stream_v2(iter(_params().items()), PEFT, st2, dtype="native"))
    assert "fp8_max_abs_err" not in V.format_sync_line_v2("adapter", st2, 0.5, 3)


def test_rx_patch_dequantizes_and_strips_marker():
    got = {}

    class Srv:
        replica_rank = 0
        rollout_rank = 0

        async def update_weights(self, weights, global_steps=None, wire_format=None, **kw):
            got["kw"] = kw
            got["w"] = {n: t async for n, t in weights}

    stats = {}
    items = list(V.adapter_stream_v2(iter(_params().items()), PEFT, stats, dtype="fp8"))

    class Eng:
        wire_format = "named_tensors"

        def receive_weights(self, global_steps=None):
            return iter(items)

    mod = types.SimpleNamespace(CheckpointEngineWorker=type("W", (), {"update_weights": lambda self, global_steps=None: None}))
    assert V.patch_checkpoint_worker_v2(mod) is True and V.patch_checkpoint_worker_v2(mod) is False
    w = mod.CheckpointEngineWorker()
    w.checkpoint_engine, w.server_adapter = Eng(), Srv()
    asyncio.run(w.update_weights(global_steps=2))
    assert V.WIRE_KEY not in got["kw"]["peft_config"] and got["kw"]["base_sync_done"] is True
    exact = {n: t for n, t in _params().items() if "lora_" in n}
    assert set(got["w"]) == set(exact)
    for n, t in got["w"].items():
        assert t.dtype == torch.bfloat16
        amax = float(exact[n].float().abs().max())
        assert float((t.float() - exact[n].float()).abs().max()) <= 0.07 * amax + 1e-30


def test_every_k_schedule():
    assert [s for s in range(0, 11) if V.should_push(s, 1)] == list(range(11))
    assert [s for s in range(0, 11) if V.should_push(s, 3)] == [0, 1, 3, 6, 9]
    assert [s for s in range(0, 11) if V.should_push(s, 4)] == [0, 1, 4, 8]
    assert V.should_push(None, 5) and V.should_push(1, 100) and V.should_push(0, 100) and not V.should_push(2, 100)


def test_env_parsing():
    assert V.sync_dtype("") == "native" and V.sync_dtype("bf16") == "native" and V.sync_dtype("FP8") == "fp8"
    with pytest.raises(ValueError):
        V.sync_dtype("int4")
    assert V.sync_every("") == 1 and V.sync_every("4") == 4
    for bad in ("0", "-2", "x"):
        with pytest.raises(ValueError):
            V.sync_every(bad)


def test_manager_skip_path(monkeypatch):
    calls = []

    class Base:
        def update_weights(self, global_steps=None):
            calls.append(global_steps)
            return {"pushed": global_steps}

    monkeypatch.setattr(S, "make_manager_class", lambda: Base)
    monkeypatch.setenv("S5_SYNC_EVERY", "3")
    M = V.make_manager_class_v2()
    m = M()
    out = [m.update_weights(global_steps=s) for s in range(0, 7)]   # sync caller, no loop: plain values
    assert calls == [0, 1, 3, 6]
    assert out[2] == {} and out[4] == {} and out[3] == {"pushed": 3} and out[1] == {"pushed": 1}

    async def go():
        async def caller():
            return await m.update_weights(global_steps=2)           # async caller gets an awaitable
        return await caller()
    assert asyncio.run(go()) == {}
