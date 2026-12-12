"""[telecom_boed] split_worker_v4: split_worker_v3.SplitActorWorker with the padded peft-config sentinel (lora_ckpt_sync_v4).

The subclass is defined here so Ray pickles it by reference to this module. The actor process then imports this module,
and the install() call below runs in the process that builds the adapter stream.
"""
from telecom_boed.learn import lora_ckpt_sync_v4

lora_ckpt_sync_v4.install()

from telecom_boed.learn.split_worker_v3 import SplitActorWorker as _SplitActorWorkerV3  # noqa: E402


class SplitActorWorker(_SplitActorWorkerV3):
    pass
