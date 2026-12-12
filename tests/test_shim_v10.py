"""[telecom_boed] shim vllm031_v10: verl's fused torch-backend log-probs with a DTensor vocab weight (FSDP2's sharded lm_head.weight).
Unpatched it raises the error seen on Perlmutter (job 62274130); patched it matches the plain-tensor result, values and the gradient
w.r.t. hidden_states. One-rank gloo process group on CPU; Shard(0) DTensor (the dispatch check does not depend on world size)."""
import importlib.util
import socket
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl.utils.experimental.torch_functional")
dist = torch.distributed

SHIM = Path(__file__).resolve().parents[1] / "shims" / "vllm031_v10" / "sitecustomize.py"


def _shim():
    spec = importlib.util.spec_from_file_location("s5_shim_v10_test", SHIM)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def mesh():
    from torch.distributed.device_mesh import init_device_mesh
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    yield init_device_mesh("cpu", (1,))
    dist.destroy_process_group()


def _inputs():
    g = torch.Generator().manual_seed(0)
    h = torch.randn(2, 7, 16, generator=g, dtype=torch.float32)
    w = torch.randn(50, 16, generator=g, dtype=torch.float32)
    ids = torch.randint(0, 50, (2, 7), generator=g)
    return h, w, ids


def test_gather_dtensor(mesh):
    from torch.distributed.tensor import Shard, distribute_tensor
    s = _shim()
    _h, w, _ids = _inputs()
    dw = distribute_tensor(w, mesh, [Shard(0)])
    out = s.gather_dtensor(dw)
    assert type(out) is torch.Tensor and torch.equal(out, w)
    assert s.gather_dtensor(w) is w
    assert s.gather_dtensor(w, torch.device("cpu")) is w
    out2 = s.gather_dtensor(dw, torch.device("cpu"))
    assert type(out2) is torch.Tensor and torch.equal(out2, w)
    if torch.cuda.is_available():
        assert s.gather_dtensor(w, torch.device("cuda", 0)).is_cuda


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_fused_with_dtensor_weight(mesh, temperature):
    from torch.distributed.tensor import Shard, distribute_tensor
    from verl.utils.experimental import torch_functional as tf
    s = _shim()
    C = tf.FusedLinearForPPO
    if getattr(C, "_s5_dtensor", False):  # leave the class as found
        C.forward = C.forward.__wrapped__
        del C._s5_dtensor
    h, w, ids = _inputs()
    f = C(impl_backend="torch")
    h_ref = h.clone().requires_grad_(True)
    lp_ref, ent_ref = f.forward(hidden_states=h_ref, vocab_weights=w, input_ids=ids, temperature=temperature)
    (lp_ref.sum() + ent_ref.sum()).backward()
    dw = distribute_tensor(w, mesh, [Shard(0)])
    with pytest.raises(Exception, match="DTensor"):
        f.forward(hidden_states=h.clone(), vocab_weights=dw, input_ids=ids, temperature=temperature)
    s._patch_fused_dtensor(tf)
    try:
        h2 = h.clone().requires_grad_(True)
        lp, ent = f.forward(hidden_states=h2, vocab_weights=dw, input_ids=ids, temperature=temperature)
        (lp.sum() + ent.sum()).backward()
        torch.testing.assert_close(lp, lp_ref)
        torch.testing.assert_close(ent, ent_ref)
        torch.testing.assert_close(h2.grad, h_ref.grad)
    finally:
        C.forward = C.forward.__wrapped__
        del C._s5_dtensor
