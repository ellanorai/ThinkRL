"""Tied rewards cannot move the policy through stale AdamW momentum."""

import copy

import pytest
import torch

from tests.test_algorithms.harness import TinyPolicy, make_batch
from thinkrl.algorithms import ALGORITHMS, CONFIGS
from thinkrl.algorithms.policy_update import PolicyUpdate


@pytest.mark.parametrize("name", ["dr_grpo", "grpo", "gspo", "rloo", "reinforce", "reinforce_pp"])
def test_tie_after_valid_step_preserves_adamw_state_and_resumes(name):
    torch.manual_seed(42)
    model = TinyPolicy()
    config = CONFIGS[name]()
    for key, value in dict(group_size=7, num_samples=7, beta=0, kl_coeff=0, kl_loss_coeff=0, entropy_coeff=0).items():
        if hasattr(config, key):
            setattr(config, key, value)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.1)
    algo = ALGORITHMS[name](policy_model=model, ref_model=copy.deepcopy(model), config=config, optimizer=optimizer)

    def step(rewards):
        batch = make_batch(batch_size=7)
        del batch["old_log_probs"]
        batch["rewards"] = rewards
        metrics = algo.train_on_rollout(batch)[-1]
        assert all(torch.isfinite(torch.as_tensor(value)).all() for value in metrics.values())

    mixed = torch.arange(7).float() % 2
    step(mixed)
    before = [p.detach().clone() for p in model.parameters()]
    for dtype in (torch.float16, torch.float32):
        step(torch.full((7,), 0.0 if name == "reinforce" else 0.1, dtype=dtype))
        for param, initial in zip(model.parameters(), before, strict=True):
            assert torch.equal(param, initial)
            assert optimizer.state[param]["step"].item() == 1
    step(mixed)
    assert any(not torch.equal(param, initial) for param, initial in zip(model.parameters(), before, strict=True))


def test_accumulated_gradient_survives_zero_final_microbatch():
    model = torch.nn.Linear(1, 1, bias=False)
    update = PolicyUpdate(model, torch.optim.SGD(model.parameters(), lr=1), 2, 0)
    initial = model.weight.detach().clone()
    update.backward(model.weight.sum())
    update.backward(model.weight.sum() * 0)
    torch.testing.assert_close(model.weight, initial - 0.5)
