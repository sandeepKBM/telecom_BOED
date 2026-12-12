"""[telecom_boed] lora_ckpt_sync_v2: two OPT-IN switches on top of lora_ckpt_sync (adapter-only weight push, split-trainer GRPO).
lora_ckpt_sync.py is unchanged; with both switches off every function here gives the same stream and the same log lines as v1.

S5_SYNC_DTYPE=fp8  (default unset / bf16 / native = off)
    Trainer casts every `lora_` tensor to torch.float8_e4m3fn with ONE float32 scale per tensor (scale = amax/448, q = clamp(t/scale)) and sends
    (name + ".__s5_fp8_scale", scale[1]) right before (name, q). The sentinel config item carries {"__s5_wire": {"dtype": "fp8_e4m3fn",
    "orig": "<bf16>"}}; the rollout side (patch_checkpoint_worker_v2) strips that key, upcasts q.float()*scale back to the original dtype and
    only then lets verl/vLLM add_lora() it. Wire bytes ~ half of bf16 (plus 4 B per tensor for the scale).
    *** THIS CHANGES THE NUMBERS THE ROLLOUT SEES. *** vLLM generates with the fp8-rounded adapter (e4m3: 3 mantissa bits, relative error up
    to ~6% per element, ~3.6% of the tensor amax at worst), while the trainer keeps the exact bf16 adapter. The rollout policy therefore differs from
    the trained policy on every step (extra off-policy error on top of the one-step lag). The max abs error per push is logged on the trainer
    line as `fp8_max_abs_err=`. [s5sync-rx] lora_B_abs is computed on the DEQUANTIZED tensors, so it no longer equals the trainer's
    (which is computed on the exact tensors before the cast); scripts/s5_split_check.py's equality rule is expected to fail under fp8.
S5_SYNC_EVERY=k  (default 1 = push every step)
    Push iff step <= 1 or step % k == 0 (steps 0 = initial sync and 1 always push). Implemented in the manager (CheckpointEngineManager here):
    verl's one-step-off-policy trainer calls `checkpoint_manager.update_weights(step)` once per step (synchronously from _fit_update_weights) and
    that one call drives BOTH the sender workers and the receiver workers (process-group build, NCCL send/receive, kv-cache release/resume).
    Returning before it therefore skips all sides together: nothing is half-started, no receiver waits for a sender. Skipped steps log
    `[s5sync] skipped step=N`. Rollout then runs on the adapter of the last push (lag grows from 1 to up to k steps).
Both switches only matter for the adapter-only path (config s5_grpo_split_b); every-k also works for config A (merged), fp8 is ignored there
(it logs `wire=native`).
Pure helpers import only torch (CPU tests); verl classes are built lazily.
"""
from __future__ import annotations

import functools
import os
import time

from telecom_boed.learn import lora_ckpt_sync as S

WIRE_KEY = "__s5_wire"
SCALE_SUFFIX = ".__s5_fp8_scale"
FP8_MAX = 448.0  # torch.finfo(torch.float8_e4m3fn).max


def sync_dtype(env=None) -> str:
    v = (os.environ.get("S5_SYNC_DTYPE", "") if env is None else env).strip().lower()
    if v in ("", "bf16", "native", "off"):
        return "native"
    if v == "fp8":
        return "fp8"
    raise ValueError(f"S5_SYNC_DTYPE={v!r}: use fp8 or leave unset")


def sync_every(env=None) -> int:
    v = (os.environ.get("S5_SYNC_EVERY", "") if env is None else env).strip()
    if not v:
        return 1
    k = int(v)
    if k < 1:
        raise ValueError(f"S5_SYNC_EVERY={v!r}: need an integer >= 1")
    return k


def should_push(step, k: int) -> bool:
    """Steps 0 (initial sync) and 1 always push; later steps push when step % k == 0."""
    if step is None or k <= 1 or step <= 1:
        return True
    return step % k == 0


def quantize_fp8(t):
    """-> (q float8_e4m3fn, scale float32 tensor of shape [1] on t's device, max_abs_err float). Dequantized value = q.float() * scale."""
    import torch
    x = t.detach().float()
    amax = float(x.abs().max()) if x.numel() else 0.0
    scale = amax / FP8_MAX if amax > 0 else 1.0
    q = (x / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    err = float((q.float() * scale - x).abs().max()) if x.numel() else 0.0
    return q, torch.tensor([scale], dtype=torch.float32, device=t.device), err


def dequantize_fp8(q, scale, dtype):
    return (q.float() * scale.float().reshape(-1)[0].to(q.device)).to(dtype)


def adapter_stream_v2(per_tensor_param, peft_config: dict, stats: dict, device=None, dtype: str = "native"):
    """As lora_ckpt_sync.adapter_stream; dtype='native' delegates to it unchanged. dtype='fp8': see module header. stats: n_tensors (LoRA
    tensors), bytes (wire bytes incl. scales), bytes_native (what bf16 would have cost), lora_B_abs (exact tensors), fp8_max_abs_err, wire."""
    if dtype == "native":
        yield from S.adapter_stream(per_tensor_param, peft_config, stats, device=device)
        stats.update(bytes_native=stats["bytes"], wire="native")
        return
    stats.update(n_tensors=0, bytes=0, bytes_native=0, lora_B_abs=0.0, fp8_max_abs_err=0.0, wire="fp8")
    orig = None
    cfg = None
    for name, t in per_tensor_param:
        if not S.is_lora_name(name):
            continue
        t = t.detach().contiguous()
        if device is not None:
            t = t.to(device)
        if orig is None:
            orig = t.dtype
            cfg = S.encode_peft_config({**peft_config, WIRE_KEY: {"dtype": "fp8_e4m3fn", "orig": str(orig).replace("torch.", "")}})
            yield S.SENTINEL, (cfg.to(device) if device is not None else cfg)
        elif t.dtype != orig:
            raise RuntimeError(f"[s5sync] fp8 wire needs one LoRA dtype, saw {orig} and {t.dtype} ({name})")
        q, scale, err = quantize_fp8(t)
        stats["n_tensors"] += 1
        stats["bytes"] += q.nbytes + scale.nbytes
        stats["bytes_native"] += t.nbytes
        stats["lora_B_abs"] += S.lora_abs(name, t)
        stats["fp8_max_abs_err"] = max(stats["fp8_max_abs_err"], err)
        yield name + SCALE_SUFFIX, scale
        yield name, q
    if cfg is None:  # no LoRA tensors at all: still send the config so the receiver fails loudly, as v1 would
        yield S.SENTINEL, (S.encode_peft_config(peft_config).to(device) if device is not None else S.encode_peft_config(peft_config))


def format_sync_line_v2(mode: str, stats: dict, seconds: float, step) -> str:
    """v1 line, then ` step=N` (so scripts/s5_split_check.py's regex still matches), then the v2 fields."""
    line = S.format_sync_line(mode, stats, seconds) + f" step={step}"
    wire = stats.get("wire", "native")
    line += f" wire={wire} bytes_native={stats.get('bytes_native', stats['bytes'])}"
    if wire == "fp8":
        line += f" fp8_max_abs_err={stats.get('fp8_max_abs_err', 0.0):.6g}"
    return line


# ---------------------------------------------------------------- rollout side

def patch_checkpoint_worker_v2(mod) -> bool:
    """Like lora_ckpt_sync.patch_checkpoint_worker, plus: strips WIRE_KEY from the peft config and upcasts fp8 tensors (scale item precedes
    its tensor). rx n_tensors counts LoRA tensors only (scale items excluded) so it equals the trainer's; bytes are wire bytes."""
    W = getattr(mod, "CheckpointEngineWorker", None)
    if W is None or getattr(W, "_s5_adapter_sync", False):
        return False
    orig_fn = W.update_weights

    @functools.wraps(orig_fn)
    async def update_weights(self, global_steps=None):
        weights = self.checkpoint_engine.receive_weights(global_steps=global_steps)
        peft_config, stream = await S.peek_peft_config(weights)
        wire = peft_config.pop(WIRE_KEY, None) if peft_config else None
        rx = {"n_tensors": 0, "bytes": 0, "lora_B_abs": 0.0}

        async def counted():
            import torch
            scales = {}
            orig = getattr(torch, wire["orig"]) if wire else None
            async for name, t in stream:
                rx["bytes"] += t.nbytes
                if wire and name.endswith(SCALE_SUFFIX):
                    scales[name[:-len(SCALE_SUFFIX)]] = t
                    continue
                if wire:
                    t = dequantize_fp8(t, scales.pop(name), orig)
                rx["n_tensors"] += 1
                rx["lora_B_abs"] += S.lora_abs(name, t)
                yield name, t

        kw = {"peft_config": peft_config, "base_sync_done": True} if peft_config else {}
        await self.server_adapter.update_weights(
            counted(), global_steps=global_steps,
            wire_format=getattr(self.checkpoint_engine, "wire_format", "named_tensors"), **kw)
        if getattr(self.server_adapter, "replica_rank", 0) == 0 and getattr(self.server_adapter, "rollout_rank", 0) == 0:
            S._log(f"[s5sync-rx] mode={'adapter' if peft_config else 'full'} n_tensors={rx['n_tensors']} bytes={rx['bytes']} "
                   f"lora_B_abs={rx['lora_B_abs']:.6g} step={global_steps} wire={'fp8' if wire else 'native'}")

    W.update_weights = update_weights
    W._s5_adapter_sync = True
    return True


# ---------------------------------------------------------------- manager (verl imported lazily)

def make_manager_class_v2():
    """v1 manager (sanity check + [s5sync-mgr] total seconds) plus the every-k skip. Safe because the one call below drives sender and receivers."""
    import asyncio
    import inspect

    _Base = S.make_manager_class()
    k = sync_every()

    class AdapterCheckpointEngineManagerV2(_Base):
        def update_weights(self, global_steps: int = None):
            if should_push(global_steps, k):
                return super().update_weights(global_steps=global_steps)
            S._log(f"[s5sync] skipped step={global_steps} every={k}")
            try:
                asyncio.get_running_loop()
                caller_async = bool(inspect.currentframe().f_back.f_code.co_flags & inspect.CO_COROUTINE)
            except RuntimeError:
                caller_async = False

            if caller_async:  # same contract as verl's auto_await: an async caller awaits what it gets
                async def noop():
                    return {}
                return noop()
            return {}

    return AdapterCheckpointEngineManagerV2


def __getattr__(name):  # `telecom_boed.learn.lora_ckpt_sync_v2.CheckpointEngineManager` for rollout.checkpoint_manager_class
    if name == "CheckpointEngineManager":
        cls = make_manager_class_v2()
        globals()[name] = cls
        return cls
    raise AttributeError(name)
