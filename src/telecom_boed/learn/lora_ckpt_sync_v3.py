"""[telecom_boed] lora_ckpt_sync_v3 = lora_ckpt_sync_v2 + per-push, per-tensor checksum lines on BOTH sides of the adapter push (pass-check input for
scripts/s5_split_check_v2.py). v1/v2 files are unchanged; stream contents and wire format are identical to v2 (the checksum only reads the tensors).

Line (one per push per side, on stderr like the other [s5*] lines; trainer = rank 0 only, receiver = replica 0 rank 0):
  [s5ck] side=tx|rx step=N wire=native|fp8 n=<tensors> digest=<sha1[:12]> total=<sum over tensors of sum|t|> json={name: [sum|t|, sum t^2]} [dqjson={...}]
* json = checksums of the tensors the trainer HOLDS (tx, exact bf16 before any cast) or the receiver ends up with (rx, after dequantize under fp8).
* dqjson (tx, fp8 only) = checksums of the DEQUANTIZED tensors, i.e. what the rollout is supposed to receive: rx json must equal tx dqjson (tolerance),
  and sits within the fp8 rounding error of tx json.
* total = sum|lora_A| + sum|lora_B| over all pushed tensors; digest = hash of the rounded per-tensor values (equal digest = every tensor equal).
Checksums are float64 sums of |t| and t^2 (order-dependent only at ~1e-12 relative).
Pure helpers import only torch (CPU tests); verl classes are built lazily.
"""
from __future__ import annotations

import functools
import hashlib
import json

from telecom_boed.learn import lora_ckpt_sync as S
from telecom_boed.learn import lora_ckpt_sync_v2 as V

CK_TAG = "[s5ck]"


def tensor_ck(t):
    """[sum|t|, sum t^2] as python floats (float64 accumulation, 9 significant digits)."""
    x = t.detach().double()
    return [float(f"{float(x.abs().sum()):.9g}"), float(f"{float((x * x).sum()):.9g}")]


def ck_digest(cks: dict) -> str:
    h = hashlib.sha1()
    for name in sorted(cks):
        h.update(f"{name}:{cks[name][0]:.6g},{cks[name][1]:.6g};".encode())
    return h.hexdigest()[:12]


def format_ck_line(side: str, step, wire: str, cks: dict, dq: dict | None = None) -> str:
    total = sum(v[0] for v in cks.values())
    line = (f"{CK_TAG} side={side} step={step} wire={wire} n={len(cks)} digest={ck_digest(cks)} total={total:.9g} "
            f"json={json.dumps(cks, sort_keys=True, separators=(',', ':'))}")
    if dq is not None:
        line += f" dqjson={json.dumps(dq, sort_keys=True, separators=(',', ':'))}"
    return line


def adapter_stream_v3(per_tensor_param, peft_config: dict, stats: dict, device=None, dtype: str = "native"):
    """v2 stream unchanged; additionally fills stats["ck"] (exact checksums per LoRA tensor) and, under fp8, stats["ck_dq"] (checksums of the
    dequantized tensors, computed from the very (q, scale) items that are yielded)."""
    import torch
    exact: dict = {}
    dq: dict = {}
    stats["ck"] = exact
    if dtype == "fp8":
        stats["ck_dq"] = dq
    orig = {}

    def tap_in():
        for name, t in per_tensor_param:
            if S.is_lora_name(name):
                exact[name] = tensor_ck(t)
                orig.setdefault("dtype", t.dtype)
                yield name, t

    scales: dict = {}
    for name, t in V.adapter_stream_v2(tap_in(), peft_config, stats, device=device, dtype=dtype):
        if dtype == "fp8" and name != S.SENTINEL:
            if name.endswith(V.SCALE_SUFFIX):
                scales[name[:-len(V.SCALE_SUFFIX)]] = t
            else:
                dq[name] = tensor_ck(V.dequantize_fp8(t, scales.pop(name), orig.get("dtype", torch.bfloat16)))
        yield name, t


# ---------------------------------------------------------------- rollout side

def patch_checkpoint_worker_v3(mod) -> bool:
    """patch_checkpoint_worker_v2 plus the rx checksum line (same sentinel/fp8 handling, same stream passed to vLLM)."""
    W = getattr(mod, "CheckpointEngineWorker", None)
    if W is None or getattr(W, "_s5_adapter_sync", False):
        return False
    orig_fn = W.update_weights

    @functools.wraps(orig_fn)
    async def update_weights(self, global_steps=None):
        weights = self.checkpoint_engine.receive_weights(global_steps=global_steps)
        peft_config, stream = await S.peek_peft_config(weights)
        wire = peft_config.pop(V.WIRE_KEY, None) if peft_config else None
        rx = {"n_tensors": 0, "bytes": 0, "lora_B_abs": 0.0}
        cks: dict = {}

        async def counted():
            import torch
            scales = {}
            orig = getattr(torch, wire["orig"]) if wire else None
            async for name, t in stream:
                rx["bytes"] += t.nbytes
                if wire and name.endswith(V.SCALE_SUFFIX):
                    scales[name[:-len(V.SCALE_SUFFIX)]] = t
                    continue
                if wire:
                    t = V.dequantize_fp8(t, scales.pop(name), orig)
                rx["n_tensors"] += 1
                rx["lora_B_abs"] += S.lora_abs(name, t)
                if peft_config:
                    cks[name] = tensor_ck(t)
                yield name, t

        kw = {"peft_config": peft_config, "base_sync_done": True} if peft_config else {}
        await self.server_adapter.update_weights(
            counted(), global_steps=global_steps,
            wire_format=getattr(self.checkpoint_engine, "wire_format", "named_tensors"), **kw)
        if getattr(self.server_adapter, "replica_rank", 0) == 0 and getattr(self.server_adapter, "rollout_rank", 0) == 0:
            S._log(f"[s5sync-rx] mode={'adapter' if peft_config else 'full'} n_tensors={rx['n_tensors']} bytes={rx['bytes']} "
                   f"lora_B_abs={rx['lora_B_abs']:.6g} step={global_steps} wire={'fp8' if wire else 'native'}")
            if peft_config:
                S._log(format_ck_line("rx", global_steps, "fp8" if wire else "native", cks))

    W.update_weights = update_weights
    W._s5_adapter_sync = True
    return True


def __getattr__(name):  # rollout.checkpoint_manager_class=telecom_boed.learn.lora_ckpt_sync_v3.CheckpointEngineManager (v2 manager, unchanged)
    if name == "CheckpointEngineManager":
        cls = V.make_manager_class_v2()
        globals()[name] = cls
        return cls
    raise AttributeError(name)
