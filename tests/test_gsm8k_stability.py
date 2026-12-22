"""Training-only CPU checks. No network, test prompts or accelerator required."""

from pathlib import Path

import pytest
import torch
from torch import nn

from thinkrl.algorithms.copo import COPOConfig
from thinkrl.models.loss import COPOLoss


@pytest.fixture
def tasks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/colab"))
    import gsm8k_trainers

    return gsm8k_trainers


def test_no_format_reward_for_wrong_or_unparseable_answer(tasks):
    from benchmark_gsm8k_lora import verified_reward

    for bonus in [0.0, 0.1, 1.0]:
        for text in ["#### 7", "####", "42+1=43\n#### 43", "#### 42\n#### 9"]:
            assert verified_reward(text, "42", bonus=bonus)[0] == 0
        assert verified_reward("#### 42", "42", bonus=bonus)[0] == 1 + bonus
        assert verified_reward("Answer 42", "42", bonus=bonus)[0] == 1


@pytest.mark.parametrize("method", ["ppo_terminal", "vapo", "reinforce"])
def test_cpu_short_answer_direction(tasks, method, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    from benchmark_gsm8k_lora import verified_reward
    from cpu_stability import simulate

    wrong = verified_reward("#### 7", "42")[0]
    assert simulate(method, wrong, 0.0, steps=2)["short_log_odds_change"] == 0
    assert simulate(method, wrong, 1.0, steps=2)["short_log_odds_change"] < 0


def test_ppo_historical_shortcut_and_terminal_credit(tasks, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    from cpu_stability import simulate

    assert simulate("ppo", 0.1, 1.0, steps=1)["first_short_gradient"] < 0
    assert simulate("ppo_terminal", 0.0, 1.0, steps=1)["first_short_gradient"] > 0.01


def test_copo_rank_is_order_independent_and_uses_only_training_targets(tasks):
    score = tasks.gsm8k_scorer([dict(prompt_text="p", target="42")], "<eos>", True)
    rank = tasks.gsm8k_scorer([dict(prompt_text="p", target="42")], "<eos>", False, bonus=1)
    assert [rank("p", answer) for answer in ("#### 42<eos>", "42", "#### 41")] == [2, 1, 0]
    candidates = ["#### 41<eos>", "#### 42<eos>", "#### 43", "42"]
    assert [score("p", text) for text in candidates] == [0, 1, 0, 0]
    assert [score("p", text) for text in reversed(candidates)] == [0, 0, 1, 0]
    with pytest.raises(KeyError):
        score("unknown", "#### 42")


@pytest.mark.parametrize("magnitude", [0.0, 1.0, 1000.0])
def test_copo_matched_reference_rejected_draw_cannot_reverse_preference(tasks, magnitude):
    config = COPOConfig()
    tasks.configure_math("copo", config)
    criterion = COPOLoss(alpha=config.alpha, beta=config.beta, max_exploration_bonus=config.max_exploration_bonus)
    p = torch.zeros(2, requires_grad=True)
    loss, _ = criterion(p, torch.zeros_like(p), torch.full((1, 20), magnitude), nn.Identity(), 1, p[1:])
    loss.backward()
    assert p.grad[0] < 0 and p.grad[1] > 0


def test_partial_copo_accumulation_matches_single_step():
    from tests.test_algorithms.test_copo_algorithm import _algorithm, _preference_batch

    algo, _ = _algorithm()
    algo.update.accumulation = 4
    assert algo.training_step(_preference_batch())["grad_norm"] == 0.0
    before = torch.cat([p.grad.flatten() for p in algo.policy_model.parameters() if p.grad is not None]).norm().item()
    assert before > 0
    assert algo.update.flush() == pytest.approx(before, rel=1e-5)
    assert algo.update.pending == 0
