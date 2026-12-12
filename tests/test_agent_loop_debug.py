"""[telecom_boed] tau2_agent_loop smoke knobs: S5_DEBUG_REWARD (alt / rand, refused outside local_smoke runs) and
telecom_s5.user_temperature (reaches the customer-sim sampling params; default 0.0)."""
import asyncio
from types import SimpleNamespace

import pytest

from telecom_boed.learn import tau2_agent_loop as L
from test_tau2_episode import ids  # noqa: F401  (module-scoped fixture: task ids of the W3-S10 e2e fixture)


def test_debug_reward_mode_env_and_refusal(monkeypatch):
    monkeypatch.delenv("S5_DEBUG_REWARD", raising=False)
    assert L.debug_reward_mode("anything") is None
    monkeypatch.setenv("S5_DEBUG_REWARD", "alt")
    assert L.debug_reward_mode("local_smoke_L3") == "alt"
    with pytest.raises(RuntimeError, match="refused"):
        L.debug_reward_mode("s5_grpo_full")
    monkeypatch.setenv("S5_DEBUG_REWARD", "bogus")
    with pytest.raises(ValueError):
        L.debug_reward_mode("local_smoke_x")


def test_debug_reward_values():
    L._DEBUG_COUNT.clear()
    assert [L.debug_reward_value("alt", "t1") for _ in range(4)] == [0.0, 1.0, 0.0, 1.0]
    vals = [L.debug_reward_value("rand", "t2") for _ in range(64)]
    assert set(vals) == {0.0, 1.0}


def test_user_temperature_reaches_user_calls(monkeypatch, ids):
    from test_tau2_episode import FakeTok, R, Script, gens, task_by_id

    monkeypatch.delenv("S5_DEBUG_REWARD", raising=False)
    tok = FakeTok()
    tok.pad_token_id = 0
    policy, user = gens(Script(task_by_id(ids["gold"][0])))
    calls = []

    class Server:
        async def generate(self, request_id, *, prompt_ids, sampling_params, **kw):
            calls.append((kw.get("use_lora", True), dict(sampling_params)))
            g = await (policy([], [], [], None) if kw.get("use_lora", True) else user([], None))
            ids_ = R.encode(tok, g.text + "<|im_end|>")
            return SimpleNamespace(token_ids=ids_, log_probs=[-0.5] * len(ids_), stop_reason="completed")

    s5 = {"max_steps": 200, "policy_max_tokens": 64, "user_temperature": 0.7}
    cfg = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(prompt_length=10**6, response_length=10**6)),
                          get=lambda k, d=None: {"telecom_s5": s5}.get(k, d))
    loop = L.Tau2TelecomAgentLoop(trainer_config=SimpleNamespace(config=cfg), server_manager=Server(), tokenizer=tok, processor=None,
                                  dataset_cls=None, data_config=SimpleNamespace(config={}))  # both args required by real verl
    out = asyncio.run(loop.run({"temperature": 1.0, "top_p": 1.0, "top_k": -1, "logprobs": True}, extra_info={"task_id": ids["gold"][0]},
                               raw_prompt=[{"role": "user", "content": ids["gold"][0]}]))
    assert out.reward_score == 1.0
    user_calls = [c[1] for c in calls if c[0] is False]
    assert user_calls and all(c["temperature"] == 0.7 for c in user_calls)
