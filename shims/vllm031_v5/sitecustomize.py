"""[telecom_boed] vLLM 0.31 / verl-ddl compatibility shim v5 (S5 GRPO). Put this directory FIRST on PYTHONPATH (SHIM=vllm031_v5).

v5 fix (always on): verl forces calculate_entropy=True in the old-log-prob pass (trainer/ppo/ray_trainer.py _compute_old_log_prob),
and the FSDP engine (workers/engine/fsdp/transformer_impl.py prepare_model_outputs) then calls the unchunked
verl.utils.torch_functional.entropy_from_logits, which builds a full softmax copy of the logits (local smoke: 9.48 GiB at ~16k
tokens x 152k vocab, CUDA OOM). v5 replaces it with the same formula over chunks of S5_ENTROPY_CHUNK (2048) rows, in the logits'
dtype, any leading shape; nested tensors use the original.

v4 fix (always on): peft 0.21 LoraModel._get_adapter_state_dict selects adapter keys by module-name prefixes. Under verl's FSDP1
those names contain inner `_fsdp_wrapped_module.` segments, and verl's layered summon passes submodule-relative keys, so the
selection is empty and verl syncs 0 LoRA tensors to vLLM (StopIteration in vLLM). When that selection is empty but the given
state_dict has `lora_` keys, this returns them (the pre-0.21 name rule for bias="none"); a non-empty selection is returned unchanged.

v3 adds, only when S5_LORA_DEBUG=1: one stderr line per call of collect_lora_params and convert_weight_keys inside
verl.workers.engine.fsdp.transformer_impl (actor-side LoRA sync: count and sample names). Logging only.

v2 adds, only when S5_LORA_DEBUG=1: one stderr line per LoRAModel.from_lora_tensors call (tensor count, sample names, parsed
module count) and per LoRAModelManager._create_merged_loras_inplace call (sample manager module names), to find why the parsed
LoRA is empty (StopIteration). Logging only; return values are unchanged.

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
_DEBUG = os.environ.get("S5_LORA_DEBUG") == "1"
_VERL_ENGINE = "verl.workers.engine.fsdp.transformer_impl"
_PEFT_LORA = "peft.tuners.lora.model"
_VERL_F = "verl.utils.torch_functional"
_TARGETS = ({_TARGET, _PEFT_LORA, "vllm.lora.lora_model", "vllm.lora.model_manager", _VERL_ENGINE} if _DEBUG
            else {_TARGET, _PEFT_LORA})
_TARGETS = _TARGETS | {_VERL_F}


def _log(msg):
    print(f"[s5lora] pid={os.getpid()} {msg}", file=sys.stderr, flush=True)


def _patch_lora_model(mod):
    cls = getattr(mod, "LoRAModel", None)
    if cls is None or getattr(cls, "_s5_dbg", False):
        return
    orig = cls.from_lora_tensors.__func__

    def from_lora_tensors(c, *a, **kw):
        tensors = kw.get("tensors", a[1] if len(a) > 1 else None) or {}
        names = list(tensors)
        _log(f"from_lora_tensors n_tensors={len(names)} sample={names[:4]} mapper={type(kw.get('weights_mapper')).__name__}")
        out = orig(c, *a, **kw)
        _log(f"from_lora_tensors n_loras={len(out.loras)} sample={list(out.loras)[:4]}")
        return out

    cls.from_lora_tensors = classmethod(from_lora_tensors)
    cls._s5_dbg = True


def _patch_manager(mod):
    cls = getattr(mod, "LoRAModelManager", None)
    if cls is None or getattr(cls, "_s5_dbg", False):
        return
    orig = cls._create_merged_loras_inplace

    def _create_merged_loras_inplace(self, lora_model):
        _log(f"merge_inplace n_loras={len(lora_model.loras)} loras={list(lora_model.loras)[:4]} modules={list(self.modules)[:4]} "
             f"packed={dict(list(getattr(self, 'packed_modules', {}).items())[:2])}")
        return orig(self, lora_model)

    cls._create_merged_loras_inplace = _create_merged_loras_inplace
    cls._s5_dbg = True


def _patch_verl_engine(mod):
    if getattr(mod, "_s5_dbg", False):
        return

    def wrap(fname):
        orig = getattr(mod, fname, None)
        if orig is None:
            return

        def f(*a, **kw):
            out = orig(*a, **kw)
            try:
                keys = list(out.keys())
                _log(f"verl.{fname} kw={ {k: v for k, v in kw.items() if isinstance(v, (bool, int, str))} } n={len(keys)} sample={keys[:3]}")
            except Exception as e:
                _log(f"verl.{fname} (no keys: {type(out).__name__} {e})")
            return out

        setattr(mod, fname, f)

    wrap("collect_lora_params")
    wrap("convert_weight_keys")
    mod._s5_dbg = True


def _patch_peft_lora(mod):
    cls = getattr(mod, "LoraModel", None)
    if cls is None or getattr(cls, "_s5_fix", False) or not hasattr(cls, "_get_adapter_state_dict"):
        return
    orig = cls._get_adapter_state_dict.__func__

    def _get_adapter_state_dict(c, model, config, adapter_name, state_dict, unwanted_adapter_names):
        out = orig(c, model, config, adapter_name, state_dict, unwanted_adapter_names)
        if out or getattr(config, "bias", "none") != "none" or getattr(config, "use_dora", False):
            return out
        fb = {k: v for k, v in state_dict.items() if "lora_" in k}
        if fb and _DEBUG:
            _log(f"peft fallback n={len(fb)} sample={list(fb)[:2]}")
        return fb

    cls._get_adapter_state_dict = classmethod(_get_adapter_state_dict)
    cls._s5_fix = True


def chunked_entropy(orig, chunk):
    def entropy_from_logits(logits):
        import torch
        if getattr(logits, "is_nested", False) or logits.dim() < 2:
            return orig(logits)
        flat = logits.reshape(-1, logits.shape[-1])
        parts = []
        for i in range(0, flat.shape[0], chunk):
            c = flat[i:i + chunk]
            pd = torch.nn.functional.softmax(c, dim=-1)
            parts.append(torch.logsumexp(c, dim=-1) - torch.sum(pd * c, dim=-1))
        return torch.cat(parts).reshape(logits.shape[:-1])
    entropy_from_logits._s5_orig = orig
    return entropy_from_logits


def _patch_verl_f(mod):
    if getattr(mod, "_s5_chunk", False):
        return
    mod.entropy_from_logits = chunked_entropy(mod.entropy_from_logits, int(os.environ.get("S5_ENTROPY_CHUNK", "2048")))
    mod._s5_chunk = True


def _patch(mod):
    if mod.__name__ == _VERL_F:
        return _patch_verl_f(mod)
    if mod.__name__ == _PEFT_LORA:
        return _patch_peft_lora(mod)
    if mod.__name__ == _VERL_ENGINE:
        return _patch_verl_engine(mod)
    if mod.__name__ == "vllm.lora.lora_model":
        return _patch_lora_model(mod)
    if mod.__name__ == "vllm.lora.model_manager":
        return _patch_manager(mod)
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
        if name not in _TARGETS:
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
