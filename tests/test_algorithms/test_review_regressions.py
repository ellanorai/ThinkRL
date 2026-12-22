"""CPU checks for the fixed-trajectory review of the GSM8K trainers."""

import copy
from unittest.mock import patch

import pytest
import torch
from torch import nn

from thinkrl.algorithms.dapo import DAPOAlgorithm, DAPOConfig
from thinkrl.algorithms.kto import KTOAlgorithm, KTOConfig
from thinkrl.algorithms.ppo import PPOAlgorithm
from thinkrl.algorithms.vapo import VAPOAlgorithm
from thinkrl.models.loss import COPOLoss, EntropyLoss, KTOLoss


def test_kto_value_and_gradient_match_equation_8():
    scores = torch.tensor([0.2, -0.3, -0.1], requires_grad=True)
    labels = torch.tensor([1, 0, 0])
    loss, metrics = KTOLoss(beta=0.1, desirable_weight=2.0)(scores, torch.zeros(3), labels)
    assert metrics["kl_div"].item() == 0
    expected = torch.sigmoid(torch.tensor([-0.02, -0.03, -0.01]))
    torch.testing.assert_close(loss, (expected * torch.tensor([2.0, 1.0, 1.0])).mean())
    loss.backward()
    torch.testing.assert_close(scores.grad, torch.tensor([-2.0, 1.0, 1.0]) * 0.1 * expected * (1 - expected) / 3)


@pytest.mark.parametrize("label", [0, 1])
def test_kto_tied_labels_keep_individual_signal(label):
    for anchor in (None, torch.tensor(0.1, requires_grad=True)):
        p = torch.tensor([0.2, 0.0], requires_grad=True)
        loss, _ = KTOLoss()(p, torch.zeros(2), torch.full((2,), label), anchor)
        loss.backward()
        assert (p.grad < 0).all() if label else (p.grad > 0).all()
        if anchor is not None:
            assert anchor.grad is None


def test_copo_ipo_uses_unscaled_gap():
    p = torch.zeros(2, requires_grad=True)
    loss, _ = COPOLoss(beta=0.1, loss_type="ipo")(p, torch.zeros(2), None, nn.Identity(), 1)
    loss.backward()
    torch.testing.assert_close(p.grad, torch.tensor([-10.0, 10.0]))


def test_copo_large_log_ratio_is_bounded_before_exp():
    p = torch.tensor([0.0, 1000.0], requires_grad=True)
    loss, metrics = COPOLoss()(p, torch.zeros(2), torch.ones(1, 20), nn.Identity(), 1, p[1:])
    loss.backward()
    assert metrics["exploration/mean_ratio"].item() == pytest.approx(10)
    assert torch.isfinite(loss) and p.grad.abs().max() < 1


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Embedding(8, 8)

    def forward(self, input_ids, attention_mask):
        return {"logits": self.net(input_ids)}


@pytest.mark.parametrize("algo", [KTOAlgorithm, DAPOAlgorithm])
def test_entropy_predicts_next_action_and_length_excludes_prompt(algo):
    net = Policy()
    ids = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    batch = dict(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        labels=torch.tensor([[-100, -100, 2, 3], [-100, -100, -100, 4]]),
        rewards=torch.tensor([1.0, 0.0]),
        old_log_probs=torch.zeros_like(ids).float(),
        binarized_labels=torch.tensor([1, 0]),
    )
    if algo is KTOAlgorithm:
        result = algo(net, copy.deepcopy(net), config=KTOConfig(entropy_coef=0.1)).compute_loss(batch)
    else:
        instance = algo(net, config=DAPOConfig(group_size=2, entropy_coeff=0.1, use_overlong_punishment=True))
        with patch.object(instance, "compute_overlong_penalty", return_value=torch.zeros(2)) as penalty:
            result = instance.compute_loss(batch)
        assert penalty.call_args.args[0].tolist() == [2, 1]
    expected = EntropyLoss(coef=0.1)(net.net(ids)[:, :-1], batch["labels"][:, 1:] != -100)
    torch.testing.assert_close(result["entropy_loss"], expected)


@pytest.mark.parametrize("algo", [KTOAlgorithm, PPOAlgorithm, VAPOAlgorithm])
def test_zero_gradient_does_not_apply_adam_momentum(algo):
    net = Policy()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.1)
    kw = {"reference_model": copy.deepcopy(net)} if algo is KTOAlgorithm else {}
    instance = algo(net, optimizer=optimizer, **kw)
    for scale in (1.0, 0.0):
        before = net.net.weight.detach().clone()
        with patch.object(instance, "compute_loss", return_value={"loss": scale * net.net.weight.sum()}):
            instance.training_step({})
        assert torch.equal(net.net.weight, before) == (scale == 0.0)


def test_copo_rejected_draw_can_offset_pair_gradient_even_at_ratio_one():
    scores = torch.zeros(2, requires_grad=True)
    objective, metrics = COPOLoss()(scores, torch.zeros(2), torch.ones(1, 20), nn.Identity(), 1, scores[1:])
    objective.backward()
    assert metrics["exploration/mean_ratio"].item() == 1
    torch.testing.assert_close(scores.grad, torch.tensor([-0.05, -0.05]))
