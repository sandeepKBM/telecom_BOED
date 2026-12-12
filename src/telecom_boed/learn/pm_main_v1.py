"""[telecom_boed] Colocated (Perlmutter, 1 node) entry for GRPO with the flat-group drop: verl's legacy main_ppo_v0.TaskRunner (what `verl.trainer.main_ppo` runs with
trainer.use_v1=false) + estimator grpo_excl_flat registered + compute_advantage wrapped (flat/lt2 groups: response_mask 0) + RayPPOTrainer subclass that skips the actor
update when every group is dropped. verl is not edited; the patches are applied inside the TaskRunner actor process (that is where fit() runs).
Run: python -m telecom_boed.learn.pm_main_v1 --config-path <dir> --config-name <name> k=v ...   (same overrides as verl.trainer.main_ppo)."""
from __future__ import annotations

import hydra
import ray


def _raw_cls(actor_cls):
    md = getattr(actor_cls, "__ray_metadata__", None)
    return getattr(md, "modified_class", None) or getattr(actor_cls, "__ray_actor_class__")


def _make_runner():
    from verl.trainer import main_ppo_v0 as M
    raw = _raw_cls(M.TaskRunner)

    @ray.remote
    class PmTaskRunner(raw):
        def run(self, config):
            from telecom_boed.learn import grpo_adv_v3 as F
            from telecom_boed.learn.grpo_adv_v2 import register as register_excl
            import verl.trainer.ppo.ray_trainer as RT
            register_excl()
            F.register()
            F.install(RT)  # RayPPOTrainer.fit looks up compute_advantage in this module's globals
            M.RayPPOTrainer = F.legacy_trainer_cls(RT.RayPPOTrainer)  # main_ppo_v0.TaskRunner.run builds RayPPOTrainer(...) from its module globals
            return raw.run(self, config)

    return PmTaskRunner


@hydra.main(config_path=None, config_name=None, version_base=None)
def main(config):
    from verl.trainer.main_ppo import run_ppo
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config
    from verl.utils.device import auto_set_device

    auto_set_device(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    if config.trainer.get("use_v1", False):
        raise SystemExit("pm_main_v1 supports the legacy trainer only (trainer.use_v1=false, as in s5_grpo_smoke_mem_h)")
    run_ppo(config, task_runner_class=_make_runner())


if __name__ == "__main__":
    main()
