"""[telecom_boed] tied_alias_v1: drop tied-embedding aliases from the merged (full) weight stream.

Why: on a model with tie_word_embeddings=true (Qwen3-1.7B; not Qwen3-8B), the trainer's merged state dict holds the same tensor
under two names, `model.embed_tokens.weight` and `lm_head.weight`. vLLM builds lm_head with `tie_weights(model.embed_tokens)`, so both
names are ONE parameter on the rollout side. verl's NCCL checkpoint engine calls `model.load_weights(bucket)` once per bucket. vLLM
0.31's AutoWeightsLoader skips the alias `lm_head.weight` and, at the end of THAT call, raises unless the canonical
`model.embed_tokens.weight` was in the same call (utils.py _check_skipped_aliases). Each embedding copy is 622 MB on 1.7B, larger
than the 512 MB bucket, so the two names never share a bucket and every merged push fails (split try 12, arm A).

Fix: when the model config ties the embeddings, the sender drops `lm_head.weight`. Nothing is lost: on both sides lm_head IS
embed_tokens, so loading embed_tokens updates lm_head. Untied models (Qwen3-8B) pass through unchanged. Side effect for the byte
baseline: a tied model's merged push no longer carries the redundant second copy (622 MB on 1.7B).
"""
from __future__ import annotations

TIED_ALIASES = ("lm_head.weight",)


def tied_aliases(tie_word_embeddings: bool) -> frozenset[str]:
    return frozenset(TIED_ALIASES) if tie_word_embeddings else frozenset()


def tie_flag_from_path(model_path: str) -> bool:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=False)
    tie = getattr(cfg, "tie_word_embeddings", None)
    if tie is None and hasattr(cfg, "get_text_config"):
        tie = getattr(cfg.get_text_config(), "tie_word_embeddings", None)
    return bool(tie)


def drop_aliases(per_tensor, aliases, stats: dict):
    """Yield (name, tensor) except names in `aliases`; count what was dropped in stats['dropped'] / stats['dropped_bytes']."""
    stats.setdefault("dropped", [])
    stats.setdefault("dropped_bytes", 0)
    for name, t in per_tensor:
        if name in aliases:
            stats["dropped"].append(name)
            stats["dropped_bytes"] += t.nbytes
            continue
        yield name, t
