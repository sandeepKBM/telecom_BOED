"""[telecom_boed] S5 split-trainer GRPO: adapter-only weight sync from the trainer node to the rollout (vLLM) node.

Why: verl v0.9.1's cross-pool sync (workers/engine_workers.py update_weights, non-naive branch) calls
`self.actor.engine.get_per_tensor_param()` with defaults. With an unmerged LoRA that gives base weights only (collect_lora_params skips
`lora_` keys when base_sync_done=False), so vLLM would never see the adapter. Two routes:
  * merged (config s5_grpo_split_a, model.lora.merge=true): stock verl path, full merged weights over NCCL (~full model bytes).
  * adapter-only (config s5_grpo_split_b, this module): only the `lora_` tensors cross; vLLM holds the base weights (loaded from disk,
    enable_lora) and gets the adapter through add_lora. Needs three pieces, all outside verl's source:
      1. SplitActorWorker (trainer side, replaces DetachActorWorker via telecom_boed.learn.split_main): sends the adapter stream.
      2. patch_checkpoint_worker (rollout side, installed by shims/vllm031_v11 when S5_ADAPTER_SYNC=1): CheckpointEngineWorker.update_weights
         reads the stream, passes peft_config + base_sync_done=True on to the vLLM server adapter (stock code drops them).
      3. AdapterCheckpointEngineManager (rollout.checkpoint_manager_class): checks the config and logs total sync seconds.
    The peft_config travels inside the stream as the first item, named SENTINEL (a uint8 tensor holding JSON), so no extra Ray call.
Every sync prints one line on the trainer: `[s5sync] mode=<adapter|full> bytes= seconds= n_tensors= lora_B_abs=`; the rollout side prints
`[s5sync-rx] mode= n_tensors= bytes= lora_B_abs=`. Pure functions here import only torch (tests run on CPU); verl classes are built lazily.
"""
from __future__ import annotations

import functools
import json
import os
import sys
import time

SENTINEL = "__s5_peft_config__"


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _json_default(o):
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def encode_peft_config(cfg: dict):
    import torch
    raw = json.dumps(cfg, default=_json_default).encode()
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()


def decode_peft_config(t) -> dict:
    return json.loads(bytes(t.detach().cpu().numpy().tobytes()).decode())


def is_lora_name(name: str) -> bool:
    return "lora_" in name


def lora_abs(name: str, t, kind: str = "lora_B") -> float:
    return float(t.float().abs().sum()) if kind in name else 0.0


def adapter_stream(per_tensor_param, peft_config: dict, stats: dict, device=None):
    """Yield (SENTINEL, config tensor) first, then only the `lora_` tensors of per_tensor_param (iterable of (name, tensor)).
    stats is filled in place: n_tensors, bytes (LoRA tensors only, not the config item), lora_B_abs. Tensors go to `device` (NCCL engine
    reads CUDA tensors through cupy)."""
    stats.update(n_tensors=0, bytes=0, lora_B_abs=0.0)
    cfg = encode_peft_config(peft_config)
    yield SENTINEL, (cfg.to(device) if device is not None else cfg)
    for name, t in per_tensor_param:
        if not is_lora_name(name):
            continue
        t = t.detach().contiguous()
        if device is not None:
            t = t.to(device)
        stats["n_tensors"] += 1
        stats["bytes"] += t.nbytes
        stats["lora_B_abs"] += lora_abs(name, t)
        yield name, t


def counted_stream(per_tensor_param, stats: dict):
    """Pass-through of the stock stream (merged/full mode) that counts tensors and bytes."""
    stats.update(n_tensors=0, bytes=0, lora_B_abs=0.0, abs_sum=0.0)
    for name, t in per_tensor_param:
        stats["n_tensors"] += 1
        stats["bytes"] += t.nbytes
        stats["abs_sum"] += float(t.detach().float().abs().sum())  # changes between syncs iff the merged weights changed
        yield name, t


def format_sync_line(mode: str, stats: dict, seconds: float) -> str:
    return (f"[s5sync] mode={mode} bytes={stats['bytes']} seconds={seconds:.3f} n_tensors={stats['n_tensors']} "
            f"lora_B_abs={stats.get('lora_B_abs', 0.0):.6g} abs_sum={stats.get('abs_sum', 0.0):.10g}")


# ---------------------------------------------------------------- rollout side

async def _aiter(it):
    if hasattr(it, "__aiter__"):
        async for x in it:
            yield x
    else:
        for x in it:
            yield x


async def peek_peft_config(weights):
    """(peft_config or None, stream with the first item put back unless it was the SENTINEL item)."""
    ait = _aiter(weights).__aiter__()
    try:
        first = await ait.__anext__()
    except StopAsyncIteration:
        async def empty():
            return
            yield  # pragma: no cover
        return None, empty()
    if first[0] == SENTINEL:
        return decode_peft_config(first[1]), ait

    async def chained():
        yield first
        async for x in ait:
            yield x
    return None, chained()


def patch_checkpoint_worker(mod) -> bool:
    """Replace CheckpointEngineWorker.update_weights in verl.checkpoint_engine.base: when the stream starts with SENTINEL, call the server
    adapter with peft_config + base_sync_done=True (so vLLM add_lora()s the adapter); otherwise behave like the stock method."""
    W = getattr(mod, "CheckpointEngineWorker", None)
    if W is None or getattr(W, "_s5_adapter_sync", False):
        return False
    orig = W.update_weights

    @functools.wraps(orig)  # keeps verl's @register dispatch attributes
    async def update_weights(self, global_steps=None):
        weights = self.checkpoint_engine.receive_weights(global_steps=global_steps)
        peft_config, stream = await peek_peft_config(weights)
        rx = {"n_tensors": 0, "bytes": 0, "lora_B_abs": 0.0}

        async def counted():
            async for name, t in stream:
                rx["n_tensors"] += 1
                rx["bytes"] += t.nbytes
                rx["lora_B_abs"] += lora_abs(name, t)
                yield name, t

        kw = {"peft_config": peft_config, "base_sync_done": True} if peft_config else {}
        await self.server_adapter.update_weights(
            counted(), global_steps=global_steps,
            wire_format=getattr(self.checkpoint_engine, "wire_format", "named_tensors"), **kw)
        if getattr(self.server_adapter, "replica_rank", 0) == 0 and getattr(self.server_adapter, "rollout_rank", 0) == 0:
            _log(f"[s5sync-rx] mode={'adapter' if peft_config else 'full'} n_tensors={rx['n_tensors']} bytes={rx['bytes']} "
                 f"lora_B_abs={rx['lora_B_abs']:.6g} step={global_steps}")

    W.update_weights = update_weights
    W._s5_adapter_sync = True
    return True


# ---------------------------------------------------------------- trainer side (verl imported lazily)

def make_split_actor_worker():
    """Build SplitActorWorker(DetachActorWorker). Mode: unmerged LoRA (model.lora.merge false) -> adapter stream; merged -> stock stream."""
    import torch

    from verl.experimental.separation.engine_workers import DetachActorWorker
    from verl.single_controller.base.decorator import Dispatch, register

    class SplitActorWorker(DetachActorWorker):
        @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
        async def update_weights(self, global_steps: int = None, mode: str = "auto"):
            effective = mode if mode != "auto" else self.config.rollout.checkpoint_engine.backend
            if effective in ("naive", "delta_sharded"):
                return await super().update_weights(global_steps=global_steps, mode=mode)
            t0 = time.time()
            stats: dict = {}
            # peft_merge / layered_summon are only set by verl on the "rollout" role, so read them from the config here
            adapter = not bool(self.config.model.get("lora", {}).get("merge", False))
            if adapter:
                per_tensor, peft_config = self.actor.engine.get_per_tensor_param(
                    layered_summon=bool(self.config.rollout.get("layered_summon", False)), base_sync_done=True)
                if peft_config is None:
                    raise RuntimeError("[s5sync] adapter sync needs a LoRA actor (peft_config is None)")
                stream = adapter_stream(per_tensor, peft_config, stats, device=torch.device("cuda", torch.cuda.current_device()))
            else:
                per_tensor, _ = self.actor.engine.get_per_tensor_param()
                stream = counted_stream(per_tensor, stats)
            metrics = await self.checkpoint_engine.send_weights(stream, global_steps=global_steps)
            if (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0:
                _log(format_sync_line("adapter" if adapter else "full", stats, time.time() - t0) + f" step={global_steps}")
            return metrics or {}

    return SplitActorWorker


def make_manager_class():
    from verl.checkpoint_engine.base import CheckpointEngineManager as _Base

    class AdapterCheckpointEngineManager(_Base):
        """rollout.checkpoint_manager_class for config s5_grpo_split_b: stock manager + sanity check + total sync seconds."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if os.environ.get("S5_ADAPTER_SYNC") != "1":
                raise RuntimeError("AdapterCheckpointEngineManager needs S5_ADAPTER_SYNC=1 (the rollout-side patch is installed by the shim)")

        def update_weights(self, global_steps: int = None):
            t0 = time.time()
            out = super().update_weights(global_steps=global_steps)
            if hasattr(out, "__await__"):  # auto_await returned a coroutine (caller awaits it)
                async def timed():
                    r = await out
                    _log(f"[s5sync-mgr] total_seconds={time.time() - t0:.3f} step={global_steps}")
                    return r
                return timed()
            _log(f"[s5sync-mgr] total_seconds={time.time() - t0:.3f} step={global_steps}")
            return out

    return AdapterCheckpointEngineManager


def __getattr__(name):  # so `telecom_boed.learn.lora_ckpt_sync.CheckpointEngineManager` resolves for verl's load_class_from_fqn
    if name == "CheckpointEngineManager":
        cls = make_manager_class()
        globals()[name] = cls
        return cls
    raise AttributeError(name)
