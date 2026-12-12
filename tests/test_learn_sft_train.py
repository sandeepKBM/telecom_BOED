"""[telecom_boed] S0 C7 tests: sliced lm_head loss == full-logits loss; batching + lr schedule (CPU; needs torch, skips without it).

Run in an env with torch (e.g. `--noconftest` in a torch env): the Qwen3 model test also needs transformers, else it skips.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from telecom_boed.learn import sft_train as T  # noqa: E402


def full_loss(logits, labels):
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(), labels[:, 1:].reshape(-1), ignore_index=-100, reduction="sum")


def test_sliced_loss_equals_full_logits_toy():
    torch.manual_seed(0)
    B, L, H, V = 2, 37, 16, 53
    hidden = torch.randn(B, L, H, requires_grad=True)
    w = torch.randn(V, H, requires_grad=True)
    labels = torch.randint(0, V, (B, L))
    labels[:, :9] = -100
    labels[0, 20:25] = -100
    ref = full_loss(hidden @ w.t(), labels)
    got, n = T.sliced_lm_loss(hidden, w, labels, chunk=7)
    assert n == int((labels[:, 1:] != -100).sum())
    assert torch.allclose(got, ref, rtol=1e-5, atol=1e-5)
    g_ref = torch.autograd.grad(ref, [hidden, w])
    g = torch.autograd.grad(got, [hidden, w])
    for a, b in zip(g, g_ref):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-5)
    # no label positions: zero loss, no crash
    z, n0 = T.sliced_lm_loss(hidden, w, torch.full((B, L), -100))
    assert n0 == 0 and float(z) == 0.0


def test_sliced_loss_equals_full_logits_tiny_qwen3():
    tr = pytest.importorskip("transformers")
    cfg = tr.Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=8, max_position_embeddings=128, tie_word_embeddings=False)
    torch.manual_seed(0)
    model = tr.Qwen3ForCausalLM(cfg).eval()
    ids = torch.randint(0, 97, (1, 40))
    labels = ids.clone()
    labels[:, :15] = -100
    labels[:, 30:33] = -100
    with torch.no_grad():
        ref = full_loss(model(input_ids=ids).logits, labels)
        got = T.Trainee(model)(ids, labels)
    assert torch.allclose(got, ref, rtol=1e-4, atol=1e-4)
    # gradient through the trainee wrapper reaches the base weights
    model.train()
    T.Trainee(model)(ids, labels).backward()
    assert model.model.layers[0].self_attn.q_proj.weight.grad is not None


def test_batches_and_schedule():
    b0, b0b, b1 = T.batches(100, 16, 0, 0), T.batches(100, 16, 0, 0), T.batches(100, 16, 1, 0)
    assert len(b0) == 6 and b0 == b0b and b0 != b1 and all(len(x) == 16 for x in b0)  # last partial batch dropped, deterministic, reshuffled per epoch
    assert len({i for x in b0 for i in x}) == 96
    total = 100
    lrs = [T.cosine_lr(s, total, 1e-4) for s in range(total)]
    assert lrs[0] < lrs[2] and lrs[2] == pytest.approx(1e-4) and max(lrs) == pytest.approx(1e-4)  # 3% warmup = 3 steps
    assert lrs[-1] < 1e-6 and all(a >= b - 1e-12 for a, b in zip(lrs[3:], lrs[4:]))
