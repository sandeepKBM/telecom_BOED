"""[telecom_boed] shim vllm031_v5: chunked entropy_from_logits equals verl's unchunked formula (values and gradients)."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

SHIM = Path(__file__).resolve().parents[1] / "shims" / "vllm031_v5" / "sitecustomize.py"


def _shim():
    spec = importlib.util.spec_from_file_location("s5_shim_v5_test", SHIM)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _ref(logits):  # verl/utils/torch_functional.py entropy_from_logits
    pd = torch.nn.functional.softmax(logits, dim=-1)
    return torch.logsumexp(logits, dim=-1) - torch.sum(pd * logits, dim=-1)


@pytest.mark.parametrize("shape", [(37, 101), (2, 45, 101), (1, 1, 101)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_chunked_matches_reference(shape, dtype):
    f = _shim().chunked_entropy(_ref, chunk=8)
    torch.manual_seed(0)
    x = (torch.randn(*shape) * 3).to(dtype)
    got, want = f(x), _ref(x)
    assert got.shape == want.shape and got.dtype == want.dtype
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert torch.allclose(got.float(), want.float(), atol=tol, rtol=tol)


def test_chunked_gradients_match():
    f = _shim().chunked_entropy(_ref, chunk=5)
    torch.manual_seed(1)
    x1 = torch.randn(3, 7, 33, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    f(x1).sum().backward()
    _ref(x2).sum().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-6)


def test_nested_and_1d_use_original():
    calls = []

    def orig(t):
        calls.append(1)
        return _ref(t)

    f = _shim().chunked_entropy(orig, chunk=4)
    f(torch.randn(11))
    assert calls == [1]
