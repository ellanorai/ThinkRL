"""Hand-computed examples of the original sequence objectives."""

import math

import pytest
import torch
from torch import nn

from thinkrl.algorithms.orpo import ORPOAlgorithm
from thinkrl.algorithms.reinforce import REINFORCEAlgorithm
from thinkrl.algorithms.rloo import RLOOAlgorithm, RLOOConfig


class LogPolicy(nn.Module):
    """Actor-like output with a known probability for each next token."""

    def __init__(self, probs):
        super().__init__()
        self.logps = nn.Parameter(torch.tensor(probs).log())

    def forward(self, input_ids, attention_mask):
        return (self.logps,)


def test_orpo_uses_geometric_mean_and_log_odds():
    algo = ORPOAlgorithm(LogPolicy([[0.9, 0.25, 1.0], [0.9, 0.2, 0.9]]))
    batch = {}
    for side, labels in (("chosen", [-100, -100, 2, 3]), ("rejected", [-100, -100, 4, -100])):
        batch[side + "_input_ids"] = torch.tensor([[0, 1, 2, 3]])
        batch[side + "_attention_mask"] = torch.ones(1, 4)
        batch[side + "_labels"] = torch.tensor([labels])
    result = algo.compute_loss(batch)
    assert result["log_odds"].item() == pytest.approx(math.log(4))
    assert result["loss"].item() == pytest.approx(math.log(2) + 0.1 * math.log(1.25))
    result["loss"].backward()
    assert algo.policy_model.logps.grad[0, 0] == 0
    assert algo.policy_model.logps.grad[1, 2] == 0
    assert torch.isfinite(algo.compute_odds_ratio(torch.zeros(1), torch.tensor([-1000.0]))).all()


def episodes():
    return {
        "input_ids": torch.zeros(2, 4, dtype=torch.long),
        "attention_mask": torch.ones(2, 4),
        "labels": torch.tensor([[-100, -100, 1, 2], [-100, -100, 3, -100]]),
        "rewards": torch.tensor([2.0, 1.0]),
    }


def test_rloo_excludes_self_and_other_prompts():
    algo = RLOOAlgorithm(LogPolicy([[0.5]]), config=RLOOConfig(num_samples=3))
    baseline = algo.compute_loo_baseline(torch.tensor([1.0, 2.0, 3.0, 7.0, 7.0, 7.0]))
    torch.testing.assert_close(baseline, torch.tensor([2.5, 2.0, 1.5, 7.0, 7.0, 7.0]))
    with pytest.raises(ValueError):
        algo.compute_loo_baseline(torch.ones(5))
    with pytest.raises(ValueError):
        RLOOConfig(num_samples=1)


def test_rloo_sequence_kl_rewards_and_detached_advantages():
    policy = LogPolicy([[0.5] * 3] * 2)
    ref = LogPolicy([[0.25] * 3] * 2)
    algo = RLOOAlgorithm(policy, ref_model=ref, config=RLOOConfig(num_samples=2, kl_coeff=0.5))
    loss = algo.compute_loss(episodes())["loss"]
    loss.backward()
    a = (1 - 0.5 * math.log(2)) / 2
    torch.testing.assert_close(policy.logps.grad, torch.tensor([[0.0, -a, -a], [0.0, a, 0.0]]))
    assert ref.logps.grad is None


def test_reinforce_sums_generated_token_scores_per_episode():
    policy = LogPolicy([[0.5] * 3] * 2)
    loss = REINFORCEAlgorithm(policy).compute_loss(episodes())["loss"]
    assert loss.item() == pytest.approx(2.5 * math.log(2))
    loss.backward()
    torch.testing.assert_close(policy.logps.grad, torch.tensor([[0.0, -1.0, -1.0], [0.0, -0.5, 0.0]]))
