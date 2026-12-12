"""[telecom_boed] Module-level SplitActorWorker for the split-trainer GRPO path (split_main_v2).

Why a module: lora_ckpt_sync.make_split_actor_worker() builds the class inside a function. verl's create_colocated_worker_cls() puts the actor
class into a local WorkerDict class that Ray cloudpickles; a function-local class is pickled BY VALUE with the globals its methods use, and that
reached a torch config module (`TypeError: cannot pickle 'ConfigModuleInstance' object`, local_smoke_split_a_20261130_184150). A class defined at
module level of an importable module is pickled by reference, like verl's own workers. Same code and behaviour as make_split_actor_worker;
the helpers (adapter_stream, counted_stream, format_sync_line) stay in lora_ckpt_sync. Importing this module needs verl and torch.
"""
import time

import torch

from telecom_boed.learn.lora_ckpt_sync import _log, adapter_stream, counted_stream, format_sync_line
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
