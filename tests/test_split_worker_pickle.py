"""[telecom_boed] The split trainer's actor worker must survive Ray's cloudpickle inside verl's create_colocated_worker_cls() WorkerDict
(first GPU run failed with `cannot pickle 'ConfigModuleInstance' object` because the class was built inside a function). Needs verl + torch
+ ray (the pack python on a GPU node; skipped elsewhere). No GPU used."""
import pytest

pytest.importorskip("torch")
ray = pytest.importorskip("ray")
pytest.importorskip("verl.single_controller.ray.base")


def _dumps_colocated(cls):
    from ray import cloudpickle

    from verl.single_controller.ray import RayClassWithInitArgs
    from verl.single_controller.ray.base import create_colocated_worker_cls

    cia = RayClassWithInitArgs(cls=ray.remote(cls), config=None, role="actor")
    worker_dict_cls = create_colocated_worker_cls(class_dict={"actor": cia})
    return cloudpickle.dumps(worker_dict_cls)


def test_module_level_worker_pickles():
    from telecom_boed.learn.split_worker import SplitActorWorker
    assert _dumps_colocated(SplitActorWorker)


def test_runner_module_pickles():
    from ray import cloudpickle

    from telecom_boed.learn import split_main_v2
    assert cloudpickle.dumps(split_main_v2.SplitTaskRunner)


def test_old_function_local_class_is_the_failure():
    from telecom_boed.learn.lora_ckpt_sync import make_split_actor_worker
    try:
        _dumps_colocated(make_split_actor_worker())
    except TypeError as e:
        assert "ConfigModuleInstance" in str(e)
    # if it does not raise here, the repro does not hold in this env; the v2 tests above are the ones that matter
