# [telecom_boed] split_main_v8 = split_main_v7 with worker split_worker_v5 (merged push drops tied-embedding aliases; tied_alias_v1).
# [telecom_boed] split_main_v7 = split_main_v6 + the rollout dump executor created after trainer init (verl one-step-off skips it).
# [telecom_boed] split_main_v6 = split_main_v5 with worker split_worker_v4 (peft-config sentinel padded to 16 bytes, lora_ckpt_sync_v4).
"""[telecom_boed] (v5 = split_main_v4 + estimator grpo_excl_flat (grpo_adv_v3: flat/lt2 groups get response_mask 0 after compute_advantage, update skipped when all dropped, s5/flat_* metrics); v4 unchanged. v4 = split_main_v3 with split_worker_v3.SplitActorWorker, i.e. per-push [s5ck] checksum lines; also registers adv estimator grpo_excl and logs s5/eval_error, s5/stream_error; otherwise unchanged) (v3 = split_main_v2 with split_worker_v2.SplitActorWorker, so S5_SYNC_DTYPE works; nothing else changed) (v2: module-level worker class, see split_worker.py) Entry for S5 split-trainer GRPO (trainer pool and rollout pool are separate Ray resource pools; only weights cross).

Same as verl.experimental.one_step_off_policy.main_ppo (OneStepTaskRunner + OneStepOffRayTrainer: generation of batch k+1 overlaps with
training on batch k, so the rollout lags the trainer by one step), with one change: the trainer-side worker is
telecom_boed.learn.lora_ckpt_sync.SplitActorWorker (logs `[s5sync]`, and sends the adapter only when model.lora.merge=false) instead of
DetachActorWorker. verl itself is not edited. Run: python -m telecom_boed.learn.split_main --config-path <dir> --config-name <name> k=v ...
The non-overlapping SeparateRayPPOTrainer is NOT usable as shipped (verl/experimental/separation/ray_trainer.py leaves
_create_actor_rollout_classes and _init_async_rollout_manager unimplemented), so there is no knob for it here.
"""
from __future__ import annotations

import asyncio
import os
import socket

import hydra
import ray


@ray.remote(num_cpus=10, max_concurrency=100)  # not on the head node, as in verl's OneStepTaskRunner
class SplitTaskRunner:
    def run(self, config):
        from pprint import pprint

        from omegaconf import OmegaConf

        from verl.experimental.one_step_off_policy.ray_trainer import OneStepOffRayTrainer
        from verl.experimental.separation.utils import create_resource_pool_manager
        from verl.single_controller.ray import RayWorkerGroup
        from verl.trainer.ppo.utils import Role, create_rl_dataset, create_rl_sampler, need_critic, need_reference_policy
        from verl.utils import hf_processor, hf_tokenizer
        from verl.utils.config import validate_config
        from verl.utils.dataset.rl_dataset import collate_fn
        from verl.utils.fs import copy_to_local
        from verl.workers.engine_workers import TrainingWorker

        from telecom_boed.learn.split_worker_v5 import SplitActorWorker

        from telecom_boed.learn import grpo_adv_v3 as F
        from telecom_boed.learn.grpo_adv_v2 import register as register_grpo_excl
        register_grpo_excl()  # algorithm.adv_estimator=grpo_excl (errored episodes excluded from group stats); harmless when unused
        F.register()  # algorithm.adv_estimator=grpo_excl_flat (+ flat groups dropped from the loss)
        import verl.experimental.separation.ray_trainer as _sep
        F.install(_sep)  # the split trainer's _fit_compute_advantage calls this module-level name; pass-through for other estimators

        class _Trainer(F.split_trainer_cls(OneStepOffRayTrainer)):  # adds s5/eval_error, s5/stream_error (sum over the batch) from reward_extra_info when present
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                # verl 0.9.1 OneStepOffRayTrainer.__init__ skips RayPPOTrainer.__init__, so _init_dump_executor() never runs and the
                # rollout dump (trainer.rollout_data_dir) fails with AttributeError '_dump_executor' (split try 13)
                if not hasattr(self, "_dump_executor"):
                    self._init_dump_executor()

            def _fit_compute_advantage(self, batch):
                batch = super()._fit_compute_advantage(batch)
                for k in ("eval_error", "stream_error"):
                    if k in batch.non_tensor_batch:
                        self.metrics[f"s5/{k}"] = float(sum(float(x) for x in batch.non_tensor_batch[k]))
                return batch

        print(f"SplitTaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        # same mapping as verl.experimental.separation.utils.create_role_worker_mapping, with our actor worker class
        train_role = Role.Actor
        async_training = config.get("async_training", {})
        if async_training.get("use_trainer_do_validate", False) or async_training.get("use_dynamic_resource_scheduling", False):
            train_role = Role.ActorRollout
        actor_cls = ray.remote(SplitActorWorker)
        role_worker_mapping = {train_role: actor_cls, Role.Critic: ray.remote(TrainingWorker)}
        if need_reference_policy(config):
            role_worker_mapping[Role.RefPolicy] = actor_cls

        validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
        local_path = copy_to_local(config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False))
        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)
        resource_pool_manager = create_resource_pool_manager(config, role_worker_mapping.keys())

        train_dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, processor,
                                          max_samples=config.data.get("train_max_samples", -1))
        val_dataset = create_rl_dataset(config.data.val_files, config.data, tokenizer, processor,
                                        max_samples=config.data.get("val_max_samples", -1))
        train_sampler = create_rl_sampler(config.data, train_dataset)
        trainer = _Trainer(
            config=config, tokenizer=tokenizer, processor=processor, role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager, ray_worker_group_cls=RayWorkerGroup, train_dataset=train_dataset,
            val_dataset=val_dataset, collate_fn=collate_fn, train_sampler=train_sampler, device_name=config.trainer.device)
        trainer.init_workers()
        asyncio.run(trainer.fit())


@hydra.main(config_path=None, config_name=None, version_base=None)
def main(config):
    from time import time

    from verl.trainer.main_ppo import run_ppo
    from verl.utils.device import auto_set_device

    start = time()
    auto_set_device(config)
    # as verl's one-step main: the rollout section tells the rollout manager which pool to build
    config.actor_rollout_ref.rollout.nnodes = config.rollout.nnodes
    config.actor_rollout_ref.rollout.n_gpus_per_node = config.rollout.n_gpus_per_node
    run_ppo(config, task_runner_class=SplitTaskRunner)
    print(f"total time: {time() - start:.2f} seconds")


if __name__ == "__main__":
    main()
