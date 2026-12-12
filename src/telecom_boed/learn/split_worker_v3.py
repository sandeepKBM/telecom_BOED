"""[telecom_boed] split_worker_v3: split_worker_v2.SplitActorWorker + one `[s5ck] side=tx` checksum line per adapter push (lora_ckpt_sync_v3.adapter_stream_v3).
Stream and [s5sync] line are the same as v2. Module level for the cloudpickle reason documented in split_worker.py. Importing needs verl and torch."""
import time

import torch

from telecom_boed.learn.lora_ckpt_sync import _log, counted_stream
from telecom_boed.learn.lora_ckpt_sync_v2 import format_sync_line_v2, sync_dtype
from telecom_boed.learn.lora_ckpt_sync_v3 import adapter_stream_v3, format_ck_line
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
        adapter = not bool(self.config.model.get("lora", {}).get("merge", False))
        dtype = sync_dtype()
        if adapter:
            per_tensor, peft_config = self.actor.engine.get_per_tensor_param(
                layered_summon=bool(self.config.rollout.get("layered_summon", False)), base_sync_done=True)
            if peft_config is None:
                raise RuntimeError("[s5sync] adapter sync needs a LoRA actor (peft_config is None)")
            stream = adapter_stream_v3(per_tensor, peft_config, stats, device=torch.device("cuda", torch.cuda.current_device()), dtype=dtype)
        else:
            per_tensor, _ = self.actor.engine.get_per_tensor_param()
            stream = counted_stream(per_tensor, stats)
        metrics = await self.checkpoint_engine.send_weights(stream, global_steps=global_steps)
        if (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0:
            _log(format_sync_line_v2("adapter" if adapter else "full", stats, time.time() - t0, global_steps))
            if adapter:
                _log(format_ck_line("tx", global_steps, stats.get("wire", "native"), stats.get("ck", {}), stats.get("ck_dq")))
        return metrics or {}
