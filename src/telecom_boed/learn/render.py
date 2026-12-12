"""[telecom_boed] S0 C6: Qwen3 non-thinking rendering of agent episodes into SFT sequences (token ids + loss labels). No torch import.

At inference the prompt of decision k is `apply_chat_template(msgs[:k], tools, add_generation_prompt=True, enable_thinking=False)`; it ends
with GEN = `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`. The model generates T_k = (content + tool calls) + `<|im_end|>\\n`.
History assistant turns BEFORE the last user message are rendered by the template WITHOUT a think block; those after it (tool chains) WITH
an empty one.

ONE sequence per episode:  P_1 + T_1 + D_1 + GEN + T_2 + D_2 + GEN + ...   (P_1 = prompt of decision 1, already ending in GEN;
D_k = the user/tool text between decision k and the next GEN, taken from the per-turn renders). Labels = T_k tokens only.
Known difference vs inference: assistant turns before the last user message carry the empty think block in training (4 tokens each).
`check_context_parity` is the gate: the training context of every decision, with those think blocks removed, equals the inference prompt.
When an assertion about the per-turn renders fails, the episode is emitted as one exact sample per decision instead (mode "turns").

Two backends with the same template: HF `AutoTokenizer.apply_chat_template` (when transformers is importable) or `MiniTok`
(jinja2 + `tokenizers`, the same sandboxed-jinja setup HF uses). tests/test_learn_render.py cross-checks them when both exist.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

GEN = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
THINK = "<think>\n\n</think>\n\n"
EOT = "<|im_end|>\n"


# --------------------------------------------------------------------------- tokenizer backends
class MiniTok:
    """Minimal stand-in for an HF tokenizer: tokenizer.json via `tokenizers` + the chat template from tokenizer_config.json via jinja2."""

    def __init__(self, tok_dir: str | Path):
        import jinja2
        import jinja2.exceptions
        import jinja2.ext
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        d = Path(tok_dir)
        self._tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        cfg = json.loads((d / "tokenizer_config.json").read_text())
        tmpl = cfg.get("chat_template")
        if tmpl is None and (d / "chat_template.jinja").exists():
            tmpl = (d / "chat_template.jinja").read_text()
        if isinstance(tmpl, list):  # named templates: take "default"
            tmpl = next(t["template"] for t in tmpl if t.get("name") == "default")

        def raise_exception(message: str) -> None:
            raise jinja2.exceptions.TemplateError(message)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
        env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
            x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
        env.globals["raise_exception"] = raise_exception
        self._tmpl = env.from_string(tmpl)

    def apply_chat_template(self, messages: list, tools: Optional[list] = None, add_generation_prompt: bool = False, tokenize: bool = False,
                            **kw: Any) -> str:
        assert not tokenize
        return self._tmpl.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt, **kw)

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": self._tok.encode(text, add_special_tokens=add_special_tokens).ids}


def find_tokenizer_dir(model: str = "Qwen/Qwen3-8B") -> Optional[Path]:
    """A local dir holding tokenizer.json + tokenizer_config.json for `model` (HF_HOME / HF_HUB_CACHE / known node caches), else None."""
    org, name = model.split("/")
    roots = [os.environ.get("HF_HUB_CACHE"), os.environ.get("HF_HOME") and os.path.join(os.environ["HF_HOME"], "hub"),
             "/freespace/local/ss5772/hf_cache/hub", "/data/local/ss5772/huggingface/hub"]
    for r in roots:
        if not r:
            continue
        for snap in sorted(Path(r).glob(f"models--{org}--{name}/snapshots/*")):
            if (snap / "tokenizer.json").exists() and (snap / "tokenizer_config.json").exists():
                return snap
    return None


def load_tokenizer(tok_dir: str | Path, prefer_hf: bool = True) -> Any:
    if prefer_hf:
        try:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(str(tok_dir))
        except ImportError:
            pass
    return MiniTok(tok_dir)


def encode(tok: Any, text: str) -> list[int]:
    return list(tok(text, add_special_tokens=False)["input_ids"])


def render(tok: Any, messages: list, tools: Optional[list], gen: bool) -> str:
    return tok.apply_chat_template(messages, tools=tools, add_generation_prompt=gen, tokenize=False, enable_thinking=False)


# --------------------------------------------------------------------------- episode -> sequence
@dataclass
class Sample:
    input_ids: list[int]
    labels: list[int]
    mode: str  # "episode" | "turns"
    n_target: int = 0
    pieces: list[tuple[str, bool]] = field(default_factory=list)  # (text, has_loss) in order, for the parity gate


def _strip_think(s: str) -> str:
    return s.replace(THINK, "")


def decision_pieces(tok: Any, messages: list, tools: Optional[list], train_idx: Sequence[int]) -> list[tuple[str, bool]]:
    """Pieces [(text, has_loss)] of the one-sequence layout. Raises AssertionError when a per-turn render does not line up."""
    pieces: list[tuple[str, bool]] = []
    prev_full: Optional[str] = None
    for n, i in enumerate(train_idx):
        assert messages[i]["role"] == "assistant", f"train_idx {i} is not an assistant message"
        prompt = render(tok, messages[:i], tools, True)
        full = render(tok, messages[: i + 1], tools, False)
        assert prompt.endswith(GEN), "prompt does not end with the non-thinking generation prefix"
        assert full.startswith(prompt), f"render(msgs[:{i + 1}]) does not extend render(msgs[:{i}], gen=True)"
        target = full[len(prompt):]
        assert target.endswith(EOT) and THINK not in target, "unexpected target tail"
        if n == 0:
            pieces.append((prompt, False))
        else:
            assert prompt.count(THINK) <= prompt.count("<|im_start|>assistant\n"), "think block outside an assistant turn"
            body = _strip_think(prompt[: -len(GEN)])
            assert body.startswith(prev_full), f"render(msgs[:{i}]) does not extend the previous decision's render (think-stripped)"
            pieces.append((body[len(prev_full):], False))
            pieces.append((GEN, False))
        pieces.append((target, True))
        prev_full = _strip_think(full)
    return pieces


def _encode_pieces(tok: Any, pieces: list[tuple[str, bool]]) -> tuple[list[int], list[int]]:
    ids: list[int] = []
    lab: list[int] = []
    for text, loss in pieces:
        t = encode(tok, text)
        ids += t
        lab += t if loss else [-100] * len(t)
    return ids, lab


def render_episode(tok: Any, messages: list, tools: Optional[list], train_idx: Sequence[int], max_len: int = 16384,
                   check_joint: bool = True) -> tuple[list[Sample], dict]:
    """-> (samples, stats). stats: mode, dropped_too_long, joint_mismatch, n_tokens, n_target. One episode sample, or per-decision samples on fallback."""
    stats = {"mode": "episode", "dropped_too_long": 0, "joint_mismatch": 0, "fallback_reason": None}
    try:
        pieces = decision_pieces(tok, messages, tools, train_idx)
        ids, lab = _encode_pieces(tok, pieces)
        if check_joint and encode(tok, "".join(t for t, _ in pieces)) != ids:
            stats["joint_mismatch"] = 1  # separately tokenized pieces differ from the joint tokenization: keep (pieces are what the model sees at inference)
        if len(ids) > max_len:
            stats["dropped_too_long"] = 1
            return [], stats
        n_t = sum(1 for x in lab if x != -100)
        return [Sample(ids, lab, "episode", n_t, pieces)], stats
    except AssertionError as e:
        stats["mode"], stats["fallback_reason"] = "turns", str(e)[:200]
    out: list[Sample] = []
    for i in train_idx:
        prompt = render(tok, messages[:i], tools, True)
        full = render(tok, messages[: i + 1], tools, False)
        pieces = [(prompt, False), (full[len(prompt):], True)]
        ids, lab = _encode_pieces(tok, pieces)
        if len(ids) > max_len:
            stats["dropped_too_long"] += 1
            continue
        out.append(Sample(ids, lab, "turns", sum(1 for x in lab if x != -100), pieces))
    return out, stats


# --------------------------------------------------------------------------- parity gate
def _find_spans(ids: list[int], span: list[int]) -> list[int]:
    return [p for p in range(len(ids) - len(span) + 1) if ids[p:p + len(span)] == span]


def check_context_parity(tok: Any, messages: list, tools: Optional[list], train_idx: Sequence[int]) -> list[str]:
    """Problems found (empty list = pass). For every decision k: (a) the training context up to GEN equals render(msgs[:k], gen=True) once the
    empty think blocks are removed from both; (b) in token space (pieces tokenized separately, as in training) removing the think-block tokens
    of the earliest j earlier turns (never the final GEN) gives exactly the tokens of the inference prompt for some j; (c) the target tokens
    equal the tokens of the per-turn target."""
    problems: list[str] = []
    pieces = decision_pieces(tok, messages, tools, train_idx)
    think_ids = encode(tok, THINK)
    L = len(think_ids)
    ctx_ids: list[int] = []
    ctx_txt = ""
    k = 0
    for text, loss in pieces:
        if loss:
            i = train_idx[k]
            prompt = render(tok, messages[:i], tools, True)
            full = render(tok, messages[: i + 1], tools, False)
            if not ctx_txt.endswith(GEN) or _strip_think(ctx_txt[: -len(GEN)]) != _strip_think(prompt[: -len(GEN)]):
                problems.append(f"decision {k}: context differs from the inference prompt beyond think blocks")
            inf = encode(tok, prompt)
            starts = _find_spans(ctx_ids, think_ids)[:-1]  # the last span is the GEN of this decision: it stays
            ok = False
            for n in range(len(starts) + 1):
                drop = {q for p in starts[:n] for q in range(p, p + L)}
                if [x for j, x in enumerate(ctx_ids) if j not in drop] == inf:
                    ok = True
                    break
            if not ok:
                problems.append(f"decision {k}: context tokens minus earlier think blocks != inference prompt tokens")
            if encode(tok, text) != encode(tok, full[len(prompt):]):
                problems.append(f"decision {k}: target tokens differ")
            k += 1
        ctx_txt += text
        ctx_ids += encode(tok, text)
    return problems


def has_lm_targets(sample: Sample) -> bool:
    return sample.n_target > 0
