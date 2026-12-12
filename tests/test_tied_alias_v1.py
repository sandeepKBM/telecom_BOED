"""tied_alias_v1: the merged push drops lm_head.weight only for tied models (split try 12 arm A: vLLM 0.31 raised
"'lm_head.weight' was skipped because it is tied to 'model.embed_tokens.weight' ... not found in the checkpoint")."""
import pytest
import torch

from telecom_boed.learn import tied_alias_v1 as TA


def _stream():
    emb = torch.zeros(10, 4, dtype=torch.bfloat16)
    yield "model.embed_tokens.weight", emb
    yield "model.layers.0.self_attn.q_proj.weight", torch.ones(4, 4, dtype=torch.bfloat16)
    yield "lm_head.weight", emb  # tied: the same tensor under a second name
    yield "model.norm.weight", torch.ones(4, dtype=torch.bfloat16)


def test_tied_drops_only_lm_head():
    st = {}
    names = [n for n, _ in TA.drop_aliases(_stream(), TA.tied_aliases(True), st)]
    assert names == ["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", "model.norm.weight"]
    assert st["dropped"] == ["lm_head.weight"] and st["dropped_bytes"] == 10 * 4 * 2


def test_untied_passes_everything():
    st = {}
    names = [n for n, _ in TA.drop_aliases(_stream(), TA.tied_aliases(False), st)]
    assert "lm_head.weight" in names and len(names) == 4
    assert st["dropped"] == [] and st["dropped_bytes"] == 0


def test_dropped_alias_is_the_same_tensor_as_embed():
    items = dict(_stream())
    assert items["lm_head.weight"].data_ptr() == items["model.embed_tokens.weight"].data_ptr()


@pytest.mark.parametrize("tie", [True, False])
def test_tie_flag_from_path(tmp_path, tie):
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Qwen2Config(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                                   num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=tie)
    cfg.save_pretrained(tmp_path)
    assert TA.tie_flag_from_path(str(tmp_path)) is tie


def test_split_worker_v5_subclasses_v4_and_main_v8_uses_it():
    pytest.importorskip("verl.experimental.separation.engine_workers")
    import importlib
    import pathlib
    import sys

    from telecom_boed.learn import lora_ckpt_sync as S
    orig = S.encode_peft_config
    try:
        m5 = importlib.import_module("telecom_boed.learn.split_worker_v5")
        m4 = importlib.import_module("telecom_boed.learn.split_worker_v4")
        assert issubclass(m5.SplitActorWorker, m4.SplitActorWorker)
        assert m5.SplitActorWorker.__module__.endswith("split_worker_v5")
        src = pathlib.Path(importlib.util.find_spec("telecom_boed.learn.split_main_v8").origin).read_text()
        assert "from telecom_boed.learn.split_worker_v5 import SplitActorWorker" in src
    finally:  # importing v4 installs the padded sentinel; undo it and drop the cached modules so other tests import fresh
        S.encode_peft_config = orig
        for name in ("telecom_boed.learn.split_worker_v5", "telecom_boed.learn.split_worker_v4"):
            sys.modules.pop(name, None)
