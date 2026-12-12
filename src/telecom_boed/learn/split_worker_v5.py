"""[telecom_boed] split_worker_v5: split_worker_v4.SplitActorWorker; the merged (full) push drops tied-embedding aliases (tied_alias_v1).

Adapter pushes and the naive/delta_sharded backends are unchanged (they go to the v4/v3 code). The merged branch is the v3 merged branch
with the stream filtered: when the model config has tie_word_embeddings=true, `lm_head.weight` is not sent. One `[s5tie]` line per push
says what was dropped. Module level for the cloudpickle reason in split_worker.py.
"""
import time

import torch

from telecom_boed.learn import tied_alias_v1 as TA
from telecom_boed.learn.lora_ckpt_sync import _log, counted_stream
from telecom_boed.learn.lora_ckpt_sync_v2 import format_sync_line_v2
from telecom_boed.learn.split_worker_v4 import SplitActorWorker as _SplitActorWorkerV4
from verl.single_controller.base.decorator import Dispatch, register


class SplitActorWorker(_SplitActorWorkerV4):
    _s5_aliases = None

    def _s5_tied_aliases(self):
        if self._s5_aliases is None:
            self._s5_aliases = TA.tied_aliases(TA.tie_flag_from_path(self.config.model.path))
        return self._s5_aliases

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    async def update_weights(self, global_steps: int = None, mode: str = "auto"):
        effective = mode if mode != "auto" else self.config.rollout.checkpoint_engine.backend
        adapter = not bool(self.config.model.get("lora", {}).get("merge", False))
        if adapter or effective in ("naive", "delta_sharded"):
            return await super().update_weights(global_steps=global_steps, mode=mode)
        t0 = time.time()
        stats: dict = {}
        tie: dict = {}
        per_tensor, _ = self.actor.engine.get_per_tensor_param()
        stream = counted_stream(TA.drop_aliases(per_tensor, self._s5_tied_aliases(), tie), stats)
        metrics = await self.checkpoint_engine.send_weights(stream, global_steps=global_steps)
        if (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0:
            _log(format_sync_line_v2("full", stats, time.time() - t0, global_steps))
            _log(f"[s5tie] step={global_steps} aliases={sorted(self._s5_tied_aliases())} dropped={tie.get('dropped', [])} "
                 f"dropped_bytes={tie.get('dropped_bytes', 0)}")
        return metrics or {}
