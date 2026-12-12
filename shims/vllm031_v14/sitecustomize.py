"""[telecom_boed] vLLM 0.31 / verl-ddl compatibility shim v14 (S5 GRPO). Put this directory FIRST on PYTHONPATH (SHIM=vllm031_v14).

v14 = v13 with TWO changes: (1) the IPC-bucket patch restores the PREVIOUS expandable_segments setting after the bucket is allocated (v12/v13 always
switched it back ON, wrong when the process ran with it off); the previous value is read from PYTORCH_CUDA_ALLOC_CONF (torch's allocator setting at process
start; if the code changed it at runtime this cannot see that). (2) the S5_ADAPTER_SYNC=1 rollout patch is telecom_boed.learn.lora_ckpt_sync_v3.patch_checkpoint_worker_v3
(v2 behaviour plus per-tensor checksum lines `[s5ck] side=rx`). Everything else is byte-identical to v13.
v13 = v12 with ONE change: the S5_ADAPTER_SYNC=1 rollout patch is telecom_boed.learn.lora_ckpt_sync_v2.patch_checkpoint_worker_v2 (dequantizes the fp8 wire
format of S5_SYNC_DTYPE=fp8; for a stream without the marker it behaves as v12). Everything else is byte-identical to v12.

v11 = v10 (every v10 patch below is unchanged) plus, for the split-trainer path (verl one-step-off-policy, generation is awaited inside an event loop):
* S5_DYN_SAMPLE=1: AgentLoopManager.generate_sequences called inside a running event loop (the v10 shim printed "[s5dyn] skipped" and returned
  the unfiltered batch) now returns a coroutine. It runs telecom_boed.learn.grpo_sampling.dyn_generate in a worker thread; each generation call
  inside it is the original (un-wrapped) coroutine scheduled on the caller's loop with run_coroutine_threadsafe, so the event loop stays free.
  Same sampler, same rounds, same `[s5dyn]` log line as the synchronous path. The synchronous path (no running loop) is byte-for-byte v10.
* S5_ADAPTER_SYNC=1: verl.checkpoint_engine.base.CheckpointEngineWorker.update_weights is replaced by telecom_boed.learn.lora_ckpt_sync's version
  (rollout side of the adapter-only sync: passes peft_config + base_sync_done=True to the vLLM server adapter when the stream starts with the
  adapter marker item; logs `[s5sync-rx]`). Without the env var nothing is patched.

v10 text follows.

[telecom_boed] shim v10 header:

v10: the fused-path gather also moves the weight to hidden_states' device. With FSDP2 + offload_policy (CPUOffloadPolicy) the sharded
lm_head.weight lives on CPU outside lm_head's own forward, so v9's full_tensor() gave a CPU weight and the CUDA matmul raised
"mat2 is on cpu" (Perlmutter job 62275446). A CPU DTensor is moved to the device first (.to(device) keeps the sharding; the all-gather
then runs on the device), a plain tensor is moved with .to(device). Both are differentiable.

v9 (kept below):

v9 adds (with S5_FUSED_TEMP=1, the switch that enables the fused path): verl.utils.experimental.torch_functional.FusedLinearForPPO.forward
gathers a DTensor `vocab_weights` (or `hidden_states`) with .full_tensor() before the fused matmul. Under FSDP2 across >1 rank,
models/transformers/dense_common.forward_with_torch_backend passes self.lm_head.weight while it is still a sharded DTensor, and
aten.mm raised "got mixed torch.Tensor and DTensor" (Perlmutter job 62274130). full_tensor() is an all-gather (8B lm_head: ~1.2 GB
transient per call) and is differentiable, so a trainable lm_head would still get its sharded gradient; under LoRA lm_head is frozen.

v8 adds (only with S5_DYN_SAMPLE=1) dynamic sampling: AgentLoopManager.generate_sequences, when called synchronously (as
RayPPOTrainer.fit does), goes through telecom_boed.learn.grpo_sampling.dyn_generate: all-equal-reward groups are regenerated with
new tasks from the region sampler over S5_DYN_POOL (a GRPO task jsonl; required), at most S5_DYN_ROUNDS (default 2) extra rounds,
seed S5_DYN_SEED (default 0). Logs one `[s5dyn] {...}` line per step to stderr. An awaited call (running event loop) is unchanged.

v7 adds (only with S5_LORA_DEBUG=1) to the collect_lora_params log line: lora_A_abs / lora_B_abs = sums of |w| over the synced
lora_A / lora_B tensors. A fresh adapter has lora_B = 0, so lora_B_abs > 0 at a later sync shows the update changed the weights.

v6 adds two opt-in parts (off unless the env var is set):
* S5_MEM_LOG=1: wraps verl.workers.engine.base.BaseEngine.infer_batch / train_batch. Each call prints
  `[s5mem] rank= phase=<infer|train>_pre (peak since the last reset: weight sync, idle) and phase=<infer|train> (the call itself)
  max_alloc_gb= max_reserved_gb=`, resetting the CUDA peak stats in between. S5_MEM_SNAPSHOT=1 also records allocation history
  during the first train_batch and writes a small json summary (top live blocks by stack, at the end or at an exception such as OOM)
  to $S5_MEM_DIR (default $TMPDIR) as s5mem_snapshot_rank<r>.json.
* S5_FUSED_TEMP=1: verl's fused log-prob path (model.use_fused_kernels) asserts on a per-sample temperature tensor
  (workers/engine/fsdp/transformer_impl.py FSDPEngineWithLMHead.prepare_model_inputs). When fused kernels are on and every
  sample has the same temperature, the tensor is swapped for that Python float for this call only (then restored); a
  non-uniform tensor raises.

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
v12 adds one patch (always on): verl.workers.rollout.vllm_rollout.bucketed_weight_transfer.BucketedWeightSender._init_buffer allocates the
CUDA-IPC bucket with expandable_segments switched OFF (restored right after). With PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torch
exports the buffer as a file descriptor and the receiving vLLM worker calls pidfd_getfd on the sender process; that fails with EPERM when
Yama ptrace_scope >= 1 and the two processes are not parent/child (split mode: ray actor vs vLLM worker). A plain cudaMalloc buffer uses a
normal cudaIpc handle and needs no ptrace right. Only this one bucket changes allocator mode; no numerics change.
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
_VERL_ENGINE_BASE = "verl.workers.engine.base"
_MEM_LOG = os.environ.get("S5_MEM_LOG") == "1"
_FUSED_TEMP = os.environ.get("S5_FUSED_TEMP") == "1"
_TARGETS = ({_TARGET, _PEFT_LORA, "vllm.lora.lora_model", "vllm.lora.model_manager", _VERL_ENGINE} if _DEBUG
            else {_TARGET, _PEFT_LORA})
_AGENT_LOOP = "verl.experimental.agent_loop.agent_loop"
_VERL_FUSED = "verl.utils.experimental.torch_functional"
_DYN = os.environ.get("S5_DYN_SAMPLE") == "1"
_ADAPTER_SYNC = os.environ.get("S5_ADAPTER_SYNC") == "1"
_CKPT_BASE = "verl.checkpoint_engine.base"
_BUCKET = "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer"
_TARGETS = _TARGETS | ({_VERL_FUSED} if _FUSED_TEMP else set()) | ({_AGENT_LOOP} if _DYN else set()) | {_VERL_F} | ({_VERL_ENGINE_BASE} if _MEM_LOG else set()) | ({_VERL_ENGINE} if _FUSED_TEMP else set()) | ({_CKPT_BASE} if _ADAPTER_SYNC else set()) | {_BUCKET}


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
                extra = ""
                if fname == "collect_lora_params":
                    sa = sum(float(v.float().abs().sum()) for k, v in out.items() if "lora_A" in k and hasattr(v, "abs"))
                    sb = sum(float(v.float().abs().sum()) for k, v in out.items() if "lora_B" in k and hasattr(v, "abs"))
                    extra = f" lora_A_abs={sa:.6g} lora_B_abs={sb:.6g}"
                _log(f"verl.{fname} kw={ {k: v for k, v in kw.items() if isinstance(v, (bool, int, str))} } n={len(keys)}{extra} sample={keys[:3]}")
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


def uniform_temperature(t):
    """Python float if every element of temperature tensor t is equal, else raise (fused kernels need one temperature)."""
    lo, hi = float(t.min()), float(t.max())
    if lo != hi:
        raise RuntimeError(f"S5_FUSED_TEMP: per-sample temperatures differ ({lo}..{hi}); the fused log-prob path needs one value")
    return lo


def _patch_fused_temp(mod):
    cls = getattr(mod, "FSDPEngineWithLMHead", None)
    if cls is None or getattr(cls, "_s5_fused_temp", False):
        return
    orig = cls.prepare_model_inputs

    def prepare_model_inputs(self, micro_batch):
        import torch
        from verl.utils import tensordict_utils as tu
        t = micro_batch.get("temperature", None)
        if not (tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False) and isinstance(t, torch.Tensor)):
            return orig(self, micro_batch)
        del micro_batch["temperature"]
        micro_batch.set_non_tensor("temperature", uniform_temperature(t))
        try:
            return orig(self, micro_batch)
        finally:
            del micro_batch["temperature"]
            micro_batch["temperature"] = t

    cls.prepare_model_inputs = prepare_model_inputs
    cls._s5_fused_temp = True


def _gb(x):
    return round(x / 2**30, 3)


def _snapshot_summary(snap, top=15):
    """Live (allocated) blocks grouped by their innermost python frames -> [(gb, n, where)], largest first."""
    agg = {}
    for seg in snap.get("segments", []):
        for b in seg.get("blocks", []):
            if b.get("state") != "active_allocated":
                continue
            fr = [f"{f.get('filename', '?').split('site-packages/')[-1]}:{f.get('line')}:{f.get('name')}" for f in b.get("frames", [])
                  if str(f.get("filename", "")).endswith(".py")][:3]
            k = " < ".join(fr) or "?"
            g, n = agg.get(k, (0, 0))
            agg[k] = (g + b.get("size", 0), n + 1)
    rows = sorted(((_gb(v[0]), v[1], k) for k, v in agg.items()), reverse=True)[:top]
    return {"live_gb": round(sum(r[0] for r in rows), 3), "top": rows}


_MEM_STATE = {"snap_done": False}


def _patch_engine_base(mod):
    cls = getattr(mod, "BaseEngine", None)
    if cls is None or getattr(cls, "_s5_mem", False):
        return
    import functools
    import json

    def wrap(name, phase):
        orig = getattr(cls, name, None)
        if orig is None:
            return

        @functools.wraps(orig)
        def f(self, *a, **kw):
            import torch
            if not torch.cuda.is_available():
                return orig(self, *a, **kw)
            rank = int(os.environ.get("RANK", "0"))
            _log(f"[s5mem] rank={rank} phase={phase}_pre max_alloc_gb={_gb(torch.cuda.max_memory_allocated())} "
                 f"max_reserved_gb={_gb(torch.cuda.max_memory_reserved())}")
            torch.cuda.reset_peak_memory_stats()
            snap = phase == "train" and os.environ.get("S5_MEM_SNAPSHOT") == "1" and not _MEM_STATE["snap_done"]
            if snap:
                torch.cuda.memory._record_memory_history(max_entries=200000)
            err = None
            try:
                return orig(self, *a, **kw)
            except BaseException as e:
                err = f"{type(e).__name__}: {str(e)[:200]}"
                raise
            finally:
                _log(f"[s5mem] rank={rank} phase={phase} max_alloc_gb={_gb(torch.cuda.max_memory_allocated())} "
                     f"max_reserved_gb={_gb(torch.cuda.max_memory_reserved())} err={err}")
                if snap:
                    _MEM_STATE["snap_done"] = True
                    try:
                        summ = _snapshot_summary(torch.cuda.memory._snapshot())
                        summ.update(rank=rank, phase=phase, err=err)
                        d = os.environ.get("S5_MEM_DIR") or os.environ.get("TMPDIR", "/tmp")
                        with open(os.path.join(d, f"s5mem_snapshot_rank{rank}.json"), "w") as fh:
                            json.dump(summ, fh, indent=1)
                    except Exception as e2:  # never break training for a debug summary
                        _log(f"[s5mem] snapshot summary failed: {e2}")
                    torch.cuda.memory._record_memory_history(enabled=None)
                torch.cuda.reset_peak_memory_stats()
        setattr(cls, name, f)

    wrap("infer_batch", "infer")
    wrap("train_batch", "train")
    cls._s5_mem = True


def _patch_agent_loop(mod):
    M = getattr(mod, "AgentLoopManager", None)
    if M is None or getattr(M, "_s5dyn", False):
        return
    import asyncio
    pool = os.environ.get("S5_DYN_POOL")
    if not pool or not os.path.isfile(pool):
        raise RuntimeError(f"[s5dyn] S5_DYN_SAMPLE=1 needs S5_DYN_POOL = an existing GRPO task jsonl (got {pool!r})")
    orig = M.generate_sequences

    def generate_sequences(self, prompts):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            return _async_dyn(self, prompts, loop)
        from telecom_boed.learn import grpo_sampling as G
        smp = getattr(self, "_s5_sampler", None)
        if smp is None:
            smp = self._s5_sampler = G.RegionSampler.from_jsonl(pool, seed=int(os.environ.get("S5_DYN_SEED", "0")))
        return G.dyn_generate(lambda p: orig(self, p), prompts, smp, max_rounds=int(os.environ.get("S5_DYN_ROUNDS", "2")),
                              n_div=max(1, len(getattr(self, "agent_loop_workers", []) or [1])),
                              log=lambda m: print(m, file=sys.stderr, flush=True))

    async def _async_dyn(self, prompts, loop):
        # awaited call (verl one-step trainer): same dyn_generate in a worker thread; every generation call is the raw coroutine
        # function run on this loop (orig is verl's auto_await wrapper; __wrapped__ is the coroutine function).
        from telecom_boed.learn import grpo_sampling as G
        raw = getattr(orig, "__wrapped__", None)
        if raw is None:
            print("[s5dyn] skipped: generate_sequences has no __wrapped__ coroutine function", file=sys.stderr, flush=True)
            return await orig(self, prompts)

        def gen(p):
            return asyncio.run_coroutine_threadsafe(raw(self, p), loop).result()

        def work():
            smp = getattr(self, "_s5_sampler", None)
            if smp is None:
                smp = self._s5_sampler = G.RegionSampler.from_jsonl(pool, seed=int(os.environ.get("S5_DYN_SEED", "0")))
            return G.dyn_generate(gen, prompts, smp, max_rounds=int(os.environ.get("S5_DYN_ROUNDS", "2")),
                                  n_div=max(1, len(getattr(self, "agent_loop_workers", []) or [1])),
                                  log=lambda m: print(m, file=sys.stderr, flush=True))

        return await asyncio.to_thread(work)

    generate_sequences.__wrapped__ = orig
    M.generate_sequences = generate_sequences
    M._s5dyn = True


def gather_dtensor(x, device=None):
    """x as a plain tensor on `device` (None: x's own device): a DTensor is moved to `device` while still sharded and then
    gathered with full_tensor() (all-gather); a plain tensor is moved with .to(device). Differentiable; no copy when already there."""
    try:
        from torch.distributed.tensor import DTensor
    except Exception:  # torch without DTensor
        DTensor = None
    if DTensor is not None and isinstance(x, DTensor):
        if device is not None and x.device != device:
            x = x.to(device)
        return x.full_tensor()
    return x.to(device) if (device is not None and x.device != device) else x


def _patch_fused_dtensor(mod):
    C = getattr(mod, "FusedLinearForPPO", None)
    if C is None or getattr(C, "_s5_dtensor", False):
        return
    orig = C.forward

    def forward(self, hidden_states, vocab_weights, input_ids, temperature=1.0, *a, **kw):
        hidden_states = gather_dtensor(hidden_states)
        return orig(self, hidden_states, gather_dtensor(vocab_weights, hidden_states.device), input_ids, temperature, *a, **kw)

    forward.__wrapped__ = orig
    C.forward = forward
    C._s5_dtensor = True


def _prev_expandable(env=None):
    """v14: was expandable_segments on before the toggle? Parsed from PYTORCH_CUDA_ALLOC_CONF (last occurrence wins); absent = off (torch default)."""
    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "") if env is None else env
    val = False
    for part in conf.replace(";", ",").split(","):
        k, _, v = part.partition(":")
        if k.strip() == "expandable_segments":
            val = v.strip().lower() in ("true", "1")
    return val


def _patch_bucket_sender(mod):
    """v12: allocate the IPC bucket without expandable segments so torch exports a cudaIpc handle, not an fd (pidfd_getfd EPERM)."""
    cls = mod.BucketedWeightSender
    orig = cls._init_buffer
    if getattr(orig, "_telecom_boed_noexpand", False):
        return

    def _init_buffer(self):
        import torch
        toggled = False
        prev_expandable = _prev_expandable()
        if not self.use_shm and torch.cuda.is_available():
            try:
                torch.cuda.memory._set_allocator_settings("expandable_segments:False")
                toggled = True
            except Exception as e:  # allocator already fixed: keep going, the retest log shows whether it still fails
                _log(f"bucket sender: cannot disable expandable_segments: {e}")
        try:
            return orig(self)
        finally:
            if toggled:
                try:
                    torch.cuda.memory._set_allocator_settings(f"expandable_segments:{'True' if prev_expandable else 'False'}")
                except Exception:
                    pass
            _log(f"bucket sender: IPC bucket allocated with expandable_segments off={toggled} restored={prev_expandable}")

    _init_buffer._telecom_boed_noexpand = True
    cls._init_buffer = _init_buffer


def _patch(mod):
    if mod.__name__ == _BUCKET:
        return _patch_bucket_sender(mod)
    if mod.__name__ == _VERL_FUSED:
        return _patch_fused_dtensor(mod)
    if mod.__name__ == _AGENT_LOOP:
        return _patch_agent_loop(mod)
    if mod.__name__ == _CKPT_BASE:
        from telecom_boed.learn.lora_ckpt_sync_v3 import patch_checkpoint_worker_v3
        return patch_checkpoint_worker_v3(mod)
    if mod.__name__ == _VERL_F:
        return _patch_verl_f(mod)
    if mod.__name__ == _VERL_ENGINE_BASE:
        return _patch_engine_base(mod)
    if mod.__name__ == _PEFT_LORA:
        return _patch_peft_lora(mod)
    if mod.__name__ == _VERL_ENGINE:
        if _DEBUG:
            _patch_verl_engine(mod)
        if _FUSED_TEMP:
            _patch_fused_temp(mod)
        return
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
