"""[telecom_boed] Fix 1 + shim v14: lora_ckpt_sync_v3 checksum lines, scripts/s5_split_check_v2.py pass rules, shim v14 bucket restore. CPU only."""
import asyncio
import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from telecom_boed.learn import lora_ckpt_sync as S  # noqa: E402
from telecom_boed.learn import lora_ckpt_sync_v2 as V  # noqa: E402
from telecom_boed.learn import lora_ckpt_sync_v3 as V3  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s5_split_check_v2_t", ROOT / "scripts" / "s5_split_check_v2.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
PEFT = {"r": 4, "lora_alpha": 8, "target_modules": ["q_proj"]}


def _params(seed=0, bump=0.0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(4, 64, generator=g)
    b = torch.randn(64, 4, generator=g) * 1e-2 + 0.02  # lora_B NON-zero at start, as with the SFT adapter
    b2 = torch.randn(64, 4, generator=g) * 1e-2 + 0.03
    return {"base.q_proj.weight": torch.randn(8, 8, generator=g).to(torch.bfloat16),
            "base.q_proj.lora_A.default.weight": a.to(torch.bfloat16),
            "base.q_proj.lora_B.default.weight": (b * (1 + bump)).to(torch.bfloat16),
            "base.v_proj.lora_B.default.weight": b2.to(torch.bfloat16)}


def _tx(step, params, dtype, logs):
    st = {}
    items = list(V3.adapter_stream_v3(iter(params.items()), PEFT, st, dtype=dtype))
    logs.append(V3.format_ck_line("tx", step, st.get("wire", "native"), st["ck"], st.get("ck_dq")))
    return items


def _rx(step, items, logs, tamper=None):
    got = {}

    class Srv:
        replica_rank = 0
        rollout_rank = 0

        async def update_weights(self, weights, global_steps=None, wire_format=None, **kw):
            got["w"] = {n: t async for n, t in weights}

    class Eng:
        wire_format = "named_tensors"

        def receive_weights(self, global_steps=None):
            return iter(items)

    mod = types.SimpleNamespace(CheckpointEngineWorker=type("W", (), {"update_weights": lambda self, global_steps=None: None}))
    assert V3.patch_checkpoint_worker_v3(mod) is True and V3.patch_checkpoint_worker_v3(mod) is False
    w = mod.CheckpointEngineWorker()
    w.checkpoint_engine, w.server_adapter = Eng(), Srv()
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        asyncio.run(w.update_weights(global_steps=step))
    logs += [ln for ln in buf.getvalue().splitlines() if ln.startswith("[s5ck]")]
    return got["w"]


def _log(steps_params, dtype, every_skipped=()):
    logs = []
    for step, p in steps_params:
        _rx(step, _tx(step, p, dtype, logs), logs)
    logs += [f"[s5sync] skipped step={s} every=3" for s in every_skipped]
    return "\n".join(logs)


def test_stream_unchanged_vs_v2_and_ck_filled():
    s2, s3 = {}, {}
    a = list(V.adapter_stream_v2(iter(_params().items()), PEFT, s2, dtype="fp8"))
    b = list(V3.adapter_stream_v3(iter(_params().items()), PEFT, s3, dtype="fp8"))
    assert [n for n, _ in a] == [n for n, _ in b] and all(torch.equal(x[1], y[1]) for x, y in zip(a, b))
    assert s2["bytes"] == s3["bytes"] and len(s3["ck"]) == 3 and len(s3["ck_dq"]) == 3 and "ck_dq" not in {}
    n = {}
    list(V3.adapter_stream_v3(iter(_params().items()), PEFT, n, dtype="native"))
    assert len(n["ck"]) == 3 and "ck_dq" not in n


@pytest.mark.parametrize("dtype", ["native", "fp8"])
def test_changed_and_reached_pass(dtype):
    text = _log([(0, _params()), (1, _params(bump=0.05)), (2, _params(bump=0.1))], dtype)
    tx, rx = C.ck_lines(text)
    assert [e["step"] for e in tx] == ["0", "1", "2"] and set(rx) == {"0", "1", "2"}
    assert C.tensors_differ(tx[0]["cks"], tx[1]["cks"])
    for e in tx:
        ok, d = C.compare_rx_tx(e, rx[e["step"]])
        assert ok, d
    if dtype == "fp8":
        assert tx[0]["wire"] == "fp8" and tx[0]["dq"] and tx[0]["dq"] != tx[0]["cks"]


def test_unchanged_adapter_detected_even_with_nonzero_lora_B():
    text = _log([(0, _params()), (1, _params()), (2, _params())], "native")
    tx, _ = C.ck_lines(text)
    assert not C.tensors_differ(tx[0]["cks"], tx[2]["cks"])
    assert sum(1 for n, v in tx[0]["cks"].items() if "lora_B" in n and v[0] > 0) == 2  # v1 rule (lora_B_abs > 0) would pass


def test_per_tensor_mismatch_that_keeps_global_sum():
    # swap the two lora_B tensors' contents between sides: totals equal, per tensor not
    logs = []
    p = _params()
    items = _tx(1, p, "native", logs)
    sw = dict(items)
    kb, kv = "base.q_proj.lora_B.default.weight", "base.v_proj.lora_B.default.weight"
    sw[kb], sw[kv] = sw[kv].reshape(sw[kb].shape).clone(), sw[kb].reshape(sw[kv].shape).clone()
    _rx(1, list(sw.items()), logs)
    tx, rx = C.ck_lines("\n".join(logs))
    assert abs(sum(v[0] for v in tx[0]["cks"].values()) - sum(v[0] for v in rx["1"]["cks"].values())) < 1e-4 * 100
    ok, d = C.compare_rx_tx(tx[0], rx["1"])
    assert not ok and "differ" in d


def test_fp8_rx_must_match_dequantized_not_exact_and_bound():
    logs = []
    items = _tx(1, _params(), "fp8", logs)
    tx, _ = C.ck_lines(logs[0])
    e = tx[0]
    fake = {"step": "1", "wire": "fp8", "n": 3, "cks": {n: list(v) for n, v in e["cks"].items()}, "dq": None}
    assert C.compare_rx_tx(e, fake)[0] is False                      # exact values are not the dequantized ones (rtol 1e-5)
    off = {**fake, "cks": {n: [v[0] * 1.2, v[1]] for n, v in e["dq"].items()}}
    assert C.compare_rx_tx(e, off)[0] is False
    assert C.compare_rx_tx(e, {**fake, "cks": e["dq"]})[0] is True


def test_cli_schedule_and_changed(tmp_path):
    text = _log([(0, _params()), (1, _params(bump=0.05)), (3, _params(bump=0.1))], "native", every_skipped=[2])
    text += "\n[s5sync] mode=adapter bytes=1 seconds=1.0 n_tensors=3 lora_B_abs=1 abs_sum=0 step=0\n" * 3
    text += "from_lora_tensors n_tensors=3\n" + "actor/grad_norm:1.0\n" * 3 + "training/rollout_probs_diff_mean:0.1\n" * 3 + "[s5dyn] ok\n"
    f = tmp_path / "main.log"
    f.write_text(text)

    def run(k):
        env = {**os.environ, "S5_SYNC_EVERY": str(k)}
        r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "s5_split_check_v2.py"), str(f), "adapter", "3", "0"], env=env, capture_output=True, text=True)
        return r.returncode, r.stdout

    rc, out = run(3)
    assert rc == 0, out
    assert "lora_changed PASS" in out and "adapter_reached_rollout_worker PASS" in out and "push_schedule PASS" in out
    rc, out = run(1)  # step 2 was skipped but k=1 says it must push
    assert rc == 1 and "push_schedule FAIL" in out


def test_should_push_copy_matches_v2():
    for k in (1, 2, 3, 4):
        assert all(C.should_push(s, k) == V.should_push(s, k) for s in range(0, 20))


# ---- shim v14
def _shim():
    sp = importlib.util.spec_from_file_location("s5_shim_v14_t", ROOT / "shims" / "vllm031_v14" / "sitecustomize.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def test_shim_prev_expandable_parse():
    m = _shim()
    assert m._prev_expandable("") is False
    assert m._prev_expandable("expandable_segments:True") is True
    assert m._prev_expandable("max_split_size_mb:64,expandable_segments:False") is False
    assert m._prev_expandable("expandable_segments:True,expandable_segments:False") is False


@pytest.mark.parametrize("env,expect", [("expandable_segments:True", "expandable_segments:True"), ("", "expandable_segments:False")])
def test_shim_bucket_restores_previous(monkeypatch, env, expect):
    m = _shim()
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda.memory, "_set_allocator_settings", lambda s: calls.append(s), raising=False)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", env)

    class Sender:
        use_shm = False

        def _init_buffer(self):
            return "buf"

    m._patch_bucket_sender(types.SimpleNamespace(BucketedWeightSender=Sender))
    assert Sender()._init_buffer() == "buf"
    assert calls == ["expandable_segments:False", expect]
