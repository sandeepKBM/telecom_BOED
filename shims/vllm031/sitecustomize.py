"""[telecom_boed] vLLM 0.31 / verl-ddl compatibility shim (S5 GRPO). Put this directory FIRST on PYTHONPATH (slurm/grpo_pm_v5.sbatch).

verl-ddl's LoRA loader (verl/utils/vllm/utils.py hijack__load_adapter) calls WeightsMapper.get_unstacked_mapper() for vLLM >= 0.25;
vLLM 0.31 names that method get_rename_mapper() (same contract: drop stacked maps and None targets; vLLM's own
lora/worker_manager.py calls get_rename_mapper). This hook adds the old name as an alias when
vllm.model_executor.models.utils is imported, in every process (vLLM spawns its workers as new interpreters). It imports nothing
from vLLM itself, changes nothing when the method already exists, and then runs the next `sitecustomize` on sys.path (NERSC pymon).
"""
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys

_TARGET = "vllm.model_executor.models.utils"


def _patch(mod):
    wm = getattr(mod, "WeightsMapper", None)
    if wm is not None and not hasattr(wm, "get_unstacked_mapper") and hasattr(wm, "get_rename_mapper"):
        wm.get_unstacked_mapper = wm.get_rename_mapper
        wm._telecom_boed_shim = "get_unstacked_mapper=get_rename_mapper"


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        _patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader)
        return spec


if not any(isinstance(f, _Finder) for f in sys.meta_path):
    sys.meta_path.insert(0, _Finder())

# chain to the next sitecustomize on sys.path (this file shadows it)
_here = os.path.dirname(os.path.abspath(__file__))
_rest = [p for p in sys.path if os.path.abspath(p or ".") != _here]
_spec = importlib.machinery.PathFinder.find_spec("sitecustomize", _rest)
if _spec is not None and _spec.origin and os.path.dirname(os.path.abspath(_spec.origin)) != _here:
    try:
        _m = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_m)
    except Exception as _e:  # never block interpreter start-up
        print(f"[telecom_boed shim] chained sitecustomize failed: {_e}", file=sys.stderr)
