"""[telecom_boed] split_worker_v2: SplitActorWorker that honours S5_SYNC_DTYPE=fp8 (lora_ckpt_sync_v2.adapter_stream_v2). With the env var unset the
stream is the same as split_worker.py; the log line is the v1 line with extra fields appended after `step=`. Module level for the same cloudpickle reason as split_worker.py.
Importing needs verl and torch.
"""
import time

import torch

from telecom_boed.learn.lora_ckpt_sync import _log, counted_stream
from telecom_boed.learn.lora_ckpt_sync_v2 import adapter_stream_v2, format_sync_line_v2, sync_dtype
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
            stream = adapter_stream_v2(per_tensor, peft_config, stats, device=torch.device("cuda", torch.cuda.current_device()), dtype=sync_dtype())
        else:
            per_tensor, _ = self.actor.engine.get_per_tensor_param()
            stream = counted_stream(per_tensor, stats)
        metrics = await self.checkpoint_engine.send_weights(stream, global_steps=global_steps)
        if (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0:
            _log(format_sync_line_v2("adapter" if adapter else "full", stats, time.time() - t0, global_steps))
        return metrics or {}
