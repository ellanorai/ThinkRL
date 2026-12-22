"""Regression tests for action alignment and COPO's unranked exploration term."""

from types import SimpleNamespace

import torch

from thinkrl.algorithms.base import BaseRLHFAlgorithm
from thinkrl.algorithms.copo import ReplayBuffer
from thinkrl.algorithms.reinforce import REINFORCEAlgorithm
from thinkrl.models.loss import COPOLoss


def test_terminal_action_gets_pre_action_value_and_gradient():
    values = torch.tensor([[2.0, 3.0]], requires_grad=True)
    aligned = BaseRLHFAlgorithm.align_values_to_log_probs(None, values, torch.zeros(1, 3))
    torch.testing.assert_close(aligned, torch.tensor([[0.0, 2.0, 3.0]]))
    aligned[0, -1].backward()
    torch.testing.assert_close(values.grad, torch.tensor([[0.0, 1.0]]))


def test_padding_and_prompts_do_not_change_rewards_or_whitening():
    mask = BaseRLHFAlgorithm.completion_mask(
        torch.tensor([[-100, -100, 1, 2], [-100, 3, 4, -100]]),
        torch.tensor([[0, 1, 1, 1], [1, 1, 1, 0]]),
    )
    dense = BaseRLHFAlgorithm.action_rewards(torch.tensor([1.0, 2.0]), mask)
    torch.testing.assert_close(dense, torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 2.0, 0.0]]))
    values = torch.tensor([[100.0, 90.0, 1.0, 3.0], [80.0, 1.0, 3.0, 70.0]])
    norm = BaseRLHFAlgorithm.normalize_actions(values, mask)
    torch.testing.assert_close(norm, torch.tensor([[0.0, 0.0, -1.0, 1.0], [0.0, -1.0, 1.0, 0.0]]))


def test_reinforce_discount_stops_at_masked_actions():
    algo = SimpleNamespace(config=SimpleNamespace(gamma=0.5))
    rewards = torch.tensor([[500.0, 1.0, 2.0, 500.0]])
    returns = REINFORCEAlgorithm.compute_returns(algo, rewards, torch.tensor([[0, 1, 1, 0]]))
    torch.testing.assert_close(returns, torch.tensor([[0.0, 2.0, 2.0, 0.0]]))


def test_cfn_replay_preserves_each_visit_target():
    buffer = ReplayBuffer(2, 32)
    buffer.push(torch.ones(1, 5))
    _, first = buffer.sample(1)
    _, replay = buffer.sample(1)
    assert first.shape == (1, 32)
    assert first.abs().eq(1).all()
    torch.testing.assert_close(first, replay)


def test_copo_exploration_gradient_uses_unranked_probability_ratio():
    pair = torch.zeros(2, requires_grad=True)
    log_ratio = torch.tensor([2.0]).log().requires_grad_()
    loss, _ = COPOLoss(beta=0.1, alpha=0.2, cfn_output_dim=2)(
        pair, torch.zeros(2), torch.ones(1, 2), torch.nn.Identity(), 1, log_ratio
    )
    loss.backward()
    torch.testing.assert_close(log_ratio.grad, torch.tensor([-0.4]))
    torch.testing.assert_close(pair.grad, torch.tensor([-0.05, 0.05]))
