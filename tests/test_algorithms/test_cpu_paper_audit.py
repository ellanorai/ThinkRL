"""Small equation checks independent of model quality and sampling luck."""

from types import SimpleNamespace

import pytest
import torch

from thinkrl.algorithms.prime import PRIMEAlgorithm, PRIMEConfig
from thinkrl.algorithms.reinforce_pp import REINFORCEPPAlgorithm
from thinkrl.cli.reward_callback import exact_answer_reward, load_reward_callback
from thinkrl.models.loss import GRPOLoss, PAPOLoss
from thinkrl.training.dpo_trainer import DPOTrainer


def test_grpo_equal_response_weight_and_dr_fixed_budget():
    logp = torch.zeros(2, 3, requires_grad=True)
    mask = torch.tensor([[1, 0, 0], [1, 1, 1]])
    advantages = torch.tensor([[1.0], [-1.0]])
    args = (logp, logp.detach(), advantages, torch.zeros_like(logp), mask)
    loss, _ = GRPOLoss()(*args)
    loss.backward()
    torch.testing.assert_close(logp.grad.sum(1), torch.tensor([-0.5, 0.5]))
    token_loss, _ = GRPOLoss(per_response=False)(*args)
    torch.testing.assert_close(token_loss * mask.sum() / (2 * 4), torch.tensor(0.25))


def test_papo_expected_value_and_gradients_over_both_actions():
    # Enumerate a categorical distribution. The old sampling policy is uniform.
    x = torch.tensor([0.4, -0.4], requires_grad=True)
    y = torch.tensor([-0.2, 0.2], requires_grad=True)
    p, q = x.log_softmax(0), y.log_softmax(0)
    old = torch.full_like(p, 0.5).log()
    loss, _ = PAPOLoss(gamma=0.3, eta=0.2, beta=0)(p, q, old, torch.zeros_like(p))
    kl = (p.exp() * (p - q)).sum()
    entropy = -(p.exp() * p + q.exp() * q).sum()
    expected = -0.3 * kl + 0.2 * entropy
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(loss, (x, y), retain_graph=True), torch.autograd.grad(expected, (x, y))
    )


def test_prime_uses_one_peer_mean_and_own_horizon():
    algorithm = PRIMEAlgorithm(torch.nn.Linear(2, 2), config=PRIMEConfig(gamma=1))
    process = torch.tensor([[3.0, 99.0, 99.0], [1.0, 3.0, 4.0]])
    mask = torch.tensor([[1, 0, 0], [1, 1, 1]])
    actual = algorithm.compute_advantages(process, torch.zeros(2), mask, 2)
    torch.testing.assert_close(actual, torch.tensor([[1 / 3, 0.0, 0.0], [-1.0, 1.0, 1.0]]))


@pytest.mark.parametrize("explicit", [False, True])
def test_prime_keeps_frozen_backbone(explicit):
    model = torch.nn.Linear(2, 2)
    model.weight.requires_grad_(False)
    prm = torch.nn.Linear(2, 2) if explicit else None
    if explicit:
        prm.weight.requires_grad_(False)
    algorithm = PRIMEAlgorithm(model, prm_model=prm)
    assert not algorithm.prm_model.weight.requires_grad
    assert algorithm.prm_model.bias.requires_grad
    assert not algorithm.ref_model.bias.requires_grad


def test_single_local_sample_participates_in_global_normalization(monkeypatch):
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    remote = iter([3.0, 9.0, 1.0])
    monkeypatch.setattr(dist, "all_reduce", lambda x, op: x.add_(next(remote)))
    mean, std = REINFORCEPPAlgorithm._global_statistics(None, torch.tensor([1.0]))
    torch.testing.assert_close(mean, torch.tensor(2.0))
    torch.testing.assert_close(std, torch.tensor(1.0))


def test_truncated_pair_cannot_silently_train():
    row = dict(
        prompt_length=2,
        chosen_input_ids=[1, 2],
        chosen_attention_mask=[1, 1],
        rejected_input_ids=[1, 2, 3],
        rejected_attention_mask=[1, 1, 1],
    )
    with pytest.raises(ValueError, match="no predictable answer"):
        DPOTrainer._default_collator(SimpleNamespace(pad_token_id=0), [row])


def test_answer_callback_does_not_reward_empty_or_partial_target(tmp_path):
    with pytest.raises(ValueError, match="Missing target"):
        exact_answer_reward(["q"], ["anything"], [" "])
    assert exact_answer_reward(["q", "q"], ["142", "steps #### 42"], [42, "gold #### 42"]).tolist() == [0.0, 1.0]
    path = tmp_path / "score.py"
    path.write_text("def grade(prompts, completions, targets): return [1]")
    assert load_reward_callback(f"{path}:grade")(["q"], ["a"], targets=["a"]).item() == 1


def test_trainer_uses_resolved_generation_settings():
    from thinkrl.training.grpo_trainer import GRPOTrainer
    from thinkrl.training.prime_trainer import PRIMETrainer
    from thinkrl.training.reinforce_pp_trainer import ReinforcePPTrainer

    common = dict(tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=1), dataset=[], reward_fn=None, device="cpu")
    prime = PRIMETrainer(
        model=torch.nn.Linear(2, 2), config=PRIMEConfig(num_generations_per_prompt=3, max_new_tokens=23), **common
    )
    assert prime.generation_config.num_return_sequences == 3
    assert prime.generation_config.max_new_tokens == 23
    grpo = GRPOTrainer(model=torch.nn.Linear(2, 2), group_size=5, **common)
    assert grpo.generation_config.num_return_sequences == 5
    pp = ReinforcePPTrainer(model=torch.nn.Linear(2, 2), ref_model=torch.nn.Linear(2, 2), group_size=6, **common)
    assert pp.generation_config.num_return_sequences == 6
    assert all(t.generation_config.top_k == 0 for t in (prime, grpo, pp))
