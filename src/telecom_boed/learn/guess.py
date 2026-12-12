"""[telecom_boed] S0 C2: explicit-guess format for the SFT agent (`boed-guess`) and its scoring helpers. Pure Python, no tau2 import.

Before every reply the agent writes one line `<guess>fault P; fault P; ...</guess>` = the faults it thinks the phone had at the start
(P = probability in [0, 1], highest first). In SFT data the line is the Bayes filter's marginal (`fault_marginals` of the sidecar).
`policy_with_guess` is used by BOTH the data builder and the agent so the training prompt equals the inference prompt.
"""
from __future__ import annotations

import re
from typing import Mapping, Optional, Sequence

# All fault names of the shipped telecom catalog (env/hypotheses.load_catalog); tests/test_learn_guess.py checks this equals the catalog.
FAULT_NAMES: tuple[str, ...] = (
    "airplane_mode_on", "bad_network_preference", "bad_vpn", "bad_wifi_calling", "break_apn_mms_setting", "break_apn_settings",
    "break_app_both_permissions", "break_app_sms_permission", "break_app_storage_permission", "contract_end_suspension",
    "data_mode_off", "data_saver_mode_on", "data_usage_exceeded", "lock_sim_card_pin", "overdue_bill_suspension", "unseat_sim_card",
    "user_abroad_roaming_disabled_off", "user_abroad_roaming_disabled_on", "user_abroad_roaming_enabled_off",
)

GUESS_INSTRUCTION = (
    "Before every reply, write one line `<guess>fault P; fault P; ...</guess>` with the faults you think the phone had at the start "
    "of this conversation, highest first. P is your probability for that fault, between 0 and 1, with two decimals. "
    "Then write your reply or make your tool call. Write `<guess>none</guess>` if you have no idea. "
    "The only fault names allowed are: " + ", ".join(FAULT_NAMES) + "."
)

_BLOCK = re.compile(r"<guess>(.*?)</guess>", re.DOTALL)
_ITEM = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*[:=]?\s*(\d*\.?\d+)")


def policy_with_guess(policy: str) -> str:
    """The domain policy with GUESS_INSTRUCTION appended (the same string for data building and for the agent)."""
    return f"{policy}\n\n{GUESS_INSTRUCTION}"


def format_guess(marginals: Optional[Mapping[str, float]], thr: float = 0.05, max_n: int = 10) -> str:
    """`<guess>f P; ...</guess>`: faults with P >= thr, sorted by (-P, name), at most max_n, P with 2 dp; `<guess>none</guess>` if empty/no belief."""
    items = sorted(((f, float(p)) for f, p in (marginals or {}).items() if float(p) >= thr), key=lambda kv: (-kv[1], kv[0]))[:max_n]
    if not items:
        return "<guess>none</guess>"
    return "<guess>" + "; ".join(f"{f} {p:.2f}" for f, p in items) + "</guess>"


def split_guess(text: Optional[str]) -> tuple[Optional[dict], str]:
    """(guess dict | None, rest). Parses the FIRST `<guess>...</guess>` block; rest = text without that block, stripped.
    `<guess>none</guess>` -> ({}, rest). Any malformed item or probability outside [0, 1] -> (None, rest). No block -> (None, text.strip())."""
    text = text or ""
    m = _BLOCK.search(text)
    if m is None:
        return None, text.strip()
    rest = (text[:m.start()] + text[m.end():]).strip()
    body = m.group(1).strip()
    if body.lower() == "none":
        return {}, rest
    out: dict[str, float] = {}
    for part in body.replace("\n", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        im = _ITEM.fullmatch(part)
        if im is None:
            return _lenient(body), rest
        p = float(im.group(2))
        if not 0.0 <= p <= 1.0:
            return None, rest
        out[im.group(1)] = p
    if not out:
        return None, rest
    return out, rest


_TOK = re.compile(r"[A-Za-z_]{3,}|\d*\.\d+|\b[01]\b")


def _lenient(body: str) -> Optional[dict]:
    """Fallback (2026-11-16, for scoring untrained models): a body that is an alternating sequence of fault-name and probability
    tokens in EITHER order ("0.80;a, 0.20;b" or "a: 0.8, b: 0.2"). Names must be in FAULT_NAMES; anything else -> None."""
    toks = _TOK.findall(body)
    if not toks or len(toks) % 2:
        return None
    is_num = [t[0].isdigit() or t[0] == "." for t in toks]
    first_num = is_num[0]
    if any(is_num[i] != (first_num if i % 2 == 0 else not first_num) for i in range(len(toks))):
        return None
    out: dict[str, float] = {}
    for i in range(0, len(toks), 2):
        p_s, name = (toks[i], toks[i + 1]) if first_num else (toks[i + 1], toks[i])
        p = float(p_s)
        if name not in FAULT_NAMES or not 0.0 <= p <= 1.0:
            return None
        out[name] = p
    return out or None


# --------------------------------------------------------------------------- scoring
def brier(guess: Optional[Mapping[str, float]], true_faults: Sequence[str], vocab: Sequence[str] = FAULT_NAMES) -> Optional[float]:
    """Mean over `vocab` of (P_guess(f) - 1[f in true])^2; faults not listed in the guess count as P = 0. None if the guess did not parse."""
    if guess is None:
        return None
    t = set(true_faults)
    v = list(vocab)
    return sum((float(guess.get(f, 0.0)) - (1.0 if f in t else 0.0)) ** 2 for f in v) / len(v)


def mae_vs_filter(guess: Optional[Mapping[str, float]], marginals: Optional[Mapping[str, float]]) -> Optional[float]:
    """Mean |guess - filter marginal| over the union of fault names (missing = 0). None if either side is missing."""
    if guess is None or not marginals:
        return None
    keys = set(guess) | set(marginals)
    return sum(abs(float(guess.get(f, 0.0)) - float(marginals.get(f, 0.0))) for f in keys) / len(keys)


def set_match(guess: Optional[Mapping[str, float]], true_faults: Sequence[str], thr: float = 0.5) -> Optional[bool]:
    """True iff {f: P >= thr} equals the true fault set exactly. None if the guess did not parse."""
    if guess is None:
        return None
    return {f for f, p in guess.items() if float(p) >= thr} == set(true_faults)
