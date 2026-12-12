"""[telecom_boed] shim vllm031_v6: fused-temperature workaround, memory-log wrappers, snapshot summary; and the parity of verl's
fused torch-backend log-probs (the path S5_FUSED_TEMP unlocks) with lm_head -> log_softmax, values and gradients."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

SHIM = Path(__file__).resolve().parents[1] / "shims" / "vllm031_v6" / "sitecustomize.py"


def _shim():
    spec = importlib.util.spec_from_file_location("s5_shim_v6_test", SHIM)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_uniform_temperature():
    s = _shim()
    assert s.uniform_temperature(torch.full((5,), 0.7)) == pytest.approx(0.7)
    with pytest.raises(RuntimeError, match="differ"):
        s.uniform_temperature(torch.tensor([1.0, 0.5]))


def test_fused_temp_wrapper_swaps_and_restores():
    tensordict = pytest.importorskip("tensordict")
    pytest.importorskip("verl.utils.tensordict_utils")
    from verl.utils import tensordict_utils as tu
    s = _shim()
    seen = {}

    class FSDPEngineWithLMHead:
        def prepare_model_inputs(self, micro_batch):
            seen["t"] = micro_batch["temperature"]
            return "ok"

    mod = type("M", (), {"FSDPEngineWithLMHead": FSDPEngineWithLMHead})
    s._patch_fused_temp(mod)
    t = torch.ones(3)
    td = tensordict.TensorDict({"temperature": t, "x": torch.zeros(3, 2)}, batch_size=[3])
    tu.assign_non_tensor(td, use_fused_kernels=True)
    assert FSDPEngineWithLMHead().prepare_model_inputs(td) == "ok"
    assert isinstance(seen["t"], float) and seen["t"] == 1.0
    assert isinstance(td["temperature"], torch.Tensor) and torch.equal(td["temperature"], t)  # restored
    td2 = tensordict.TensorDict({"temperature": t, "x": torch.zeros(3, 2)}, batch_size=[3])  # fused off: untouched
    FSDPEngineWithLMHead().prepare_model_inputs(td2)
    assert isinstance(seen["t"], torch.Tensor)


def test_mem_wrappers_pass_through_without_cuda(monkeypatch):
    s = _shim()

    class BaseEngine:
        def infer_batch(self, x):
            return x + 1

        def train_batch(self, x):
            return x * 2

    mod = type("M", (), {"BaseEngine": BaseEngine})
    s._patch_engine_base(mod)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    e = BaseEngine()
    assert e.infer_batch(1) == 2 and e.train_batch(3) == 6


def test_snapshot_summary_groups_live_blocks():
    s = _shim()
    fr = [{"filename": "/x/site-packages/verl/a.py", "line": 3, "name": "f"}]
    snap = {"segments": [{"blocks": [{"state": "active_allocated", "size": 2**30, "frames": fr},
                                     {"state": "active_allocated", "size": 2**30, "frames": fr},
                                     {"state": "inactive", "size": 2**31, "frames": fr}]}]}
    out = s._snapshot_summary(snap)
    assert out["live_gb"] == 2.0 and out["top"][0][1] == 2 and "verl/a.py:3:f" in out["top"][0][2]


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_fused_torch_backend_matches_reference(temperature):
    pytest.importorskip("verl.utils.experimental.torch_functional")
    from verl.utils.experimental.torch_functional import FusedLinearForPPO
    torch.manual_seed(0)
    T, H, V = 37, 16, 101
    h1 = torch.randn(1, T, H, requires_grad=True)
    w1 = torch.randn(V, H, requires_grad=True)
    ids = torch.randint(0, V, (1, T))
    h2, w2 = h1.detach().clone().requires_grad_(True), w1.detach().clone().requires_grad_(True)
    lp, ent = FusedLinearForPPO(chunk_size=8, impl_backend="torch")(h1, w1, ids, temperature)
    logits = (h2 @ w2.T) / temperature
    ref_lp = torch.log_softmax(logits, -1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    pd = torch.softmax(logits, -1)
    ref_ent = torch.logsumexp(logits, -1) - (pd * logits).sum(-1)
    assert torch.allclose(lp, ref_lp, atol=1e-5) and torch.allclose(ent, ref_ent, atol=1e-5)
    (lp.sum() + 0.1 * ent.sum()).backward()
    (ref_lp.sum() + 0.1 * ref_ent.sum()).backward()
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5) and torch.allclose(w1.grad, w2.grad, atol=1e-5)
