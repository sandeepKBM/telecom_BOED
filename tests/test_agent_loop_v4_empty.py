"""tau2_agent_loop_v4.fix_empty_prompt + the exclusion contract with grpo_adv_v2 (CPU; pack python with verl on PYTHONPATH)."""
import torch

from telecom_boed.learn.grpo_adv_v2 import grpo_excl_core
from telecom_boed.learn.tau2_agent_loop_v4 import fix_empty_prompt


def test_nonempty_unchanged():
    p, r, m, fixed = fix_empty_prompt([5, 6], [7, 8], [1, 1], 0)
    assert (p, r, m, fixed) == ([5, 6], [7, 8], [1, 1], False)


def test_empty_prompt_gets_pad_and_zero_mask():
    p, r, m, fixed = fix_empty_prompt([], [151643], [0], 151643)  # v2 output for a no-policy-turn episode
    assert fixed and p == [151643] and r == [151643] and m == [0]
    p, r, m, fixed = fix_empty_prompt([], [], [], None)
    assert fixed and p == [0] and r == [0] and m == [0]


def test_fixed_sample_is_excluded_from_group_stats():
    # group of 4: rewards 1, 0, 1 and the fixed sample (reward 0, mask all zero) -> stats over the 3 valid samples only
    rewards = torch.zeros(4, 3)
    rewards[0, -1], rewards[2, -1] = 1.0, 1.0
    mask = torch.ones(4, 3)
    mask[3] = 0
    adv, _, st = grpo_excl_core(rewards, mask, ["g"] * 4)
    assert st["excluded"] == 1
    assert torch.all(adv[3] == 0)
    valid = torch.tensor([1.0, 0.0, 1.0])
    expect = (valid - valid.mean()) / (valid.std() + 1e-6)
    assert torch.allclose(adv[:3, 0], expect, atol=1e-5)
