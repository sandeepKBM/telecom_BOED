"""lora_ckpt_sync_v4: the padded peft-config sentinel keeps every later bucket item aligned (split try 9 failure:
"storage_offset() must be divisible by 4 to view Byte as Float ... got 1153")."""
import asyncio
import importlib

import pytest
import torch

from telecom_boed.learn import lora_ckpt_sync as S
from telecom_boed.learn import lora_ckpt_sync_v4 as P

CFG = {"r": 64, "lora_alpha": 128, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"], "x": "y" * 7}


def _items(cfg_tensor):
    g = torch.Generator().manual_seed(0)
    yield S.SENTINEL, cfg_tensor
    yield "m.q_proj.lora_A.weight", torch.randn(64, 128, generator=g).to(torch.bfloat16)
    yield "m.q_proj.lora_B.weight", torch.randn(128, 64, generator=g).to(torch.bfloat16)
    yield "m.k_proj.lora_A.weight.__s5_fp8_scale", torch.tensor([0.5], dtype=torch.float32)
    yield "m.k_proj.lora_A.weight", torch.randint(0, 255, (64, 128), dtype=torch.uint8, generator=g)
    yield "m.k_proj.lora_B.weight", torch.randn(128, 64, generator=g).to(torch.float32)


def _pack_and_view(items):
    """verl NCCL engine layout: items back to back in one uint8 bucket, each viewed in place by its dtype on receive."""
    items = list(items)
    buf = torch.cat([t.contiguous().view(-1).view(torch.uint8) for _, t in items])
    off, out = 0, {}
    for name, t in items:
        n = t.numel() * t.element_size()
        out[name] = buf[off:off + n].view(t.dtype).view(t.shape)
        off += n
    return out


def _odd_cfg():
    cfg = dict(CFG)
    while json_bytes(cfg) % 2 == 0:
        cfg["x"] += "y"
    return cfg


def json_bytes(cfg):
    return _ORIG(cfg).numel()


_ORIG = P._ORIG


def test_padded_length_and_roundtrip():
    for k in range(40):
        cfg = {**CFG, "x": "y" * k}
        t = P.encode_peft_config_padded(cfg)
        assert t.dtype == torch.uint8 and t.numel() % P.PAD == 0
        assert S.decode_peft_config(t) == S.decode_peft_config(_ORIG(cfg)) == json_roundtrip(cfg)


def json_roundtrip(cfg):
    import json
    return json.loads(json.dumps(cfg, default=S._json_default))


def test_unpadded_odd_sentinel_reproduces_the_failure():
    with pytest.raises(RuntimeError, match="storage_offset"):
        _pack_and_view(_items(_ORIG(_odd_cfg())))


def test_padded_sentinel_views_every_item_exactly():
    items = list(_items(P.encode_peft_config_padded(_odd_cfg())))
    got = _pack_and_view(items)
    for name, t in items:
        assert torch.equal(got[name], t), name
    assert S.decode_peft_config(got[S.SENTINEL]) == json_roundtrip(_odd_cfg())


def test_install_reaches_module_lookup():
    try:
        P.install()
        assert P.installed() and S.encode_peft_config is P.encode_peft_config_padded
        assert S.encode_peft_config(_odd_cfg()).numel() % P.PAD == 0
    finally:
        S.encode_peft_config = _ORIG


def test_verl_merge_weight_chunks_accepts_padded_stream():
    base = pytest.importorskip("verl.checkpoint_engine.base")
    items = list(_items(P.encode_peft_config_padded(_odd_cfg())))
    buf = torch.cat([t.contiguous().view(-1).view(torch.uint8) for _, t in items])

    async def chunks():
        off = 0
        for name, t in items:
            n = t.numel() * t.element_size()
            meta = base.TensorMeta(name=name, shape=t.shape, dtype=t.dtype, chunk_offset=0, chunk_size=n, offset=off)
            yield meta, buf[off:off + n]
            off += n

    async def run():
        return [(n, w) async for n, w in base.merge_weight_chunks(chunks(), bucket_size=1 << 20)]

    got = dict(asyncio.run(run()))
    for name, t in items:
        assert torch.equal(got[name], t), name


def test_split_worker_v4_installs_on_import():
    pytest.importorskip("verl.experimental.separation.engine_workers")
    try:
        m = importlib.import_module("telecom_boed.learn.split_worker_v4")
        v3 = importlib.import_module("telecom_boed.learn.split_worker_v3")
        assert P.installed()
        assert issubclass(m.SplitActorWorker, v3.SplitActorWorker) and m.SplitActorWorker.__module__.endswith("split_worker_v4")
    finally:
        S.encode_peft_config = _ORIG
