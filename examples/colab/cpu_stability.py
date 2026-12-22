"""Reproduce update direction on fixed trajectories without generation or CUDA."""

import os


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import json

from gsm8k_trainers import configure_math
import torch
from torch import nn

from thinkrl.algorithms.ppo import PPOAlgorithm, PPOConfig
from thinkrl.algorithms.reinforce import REINFORCEAlgorithm
from thinkrl.algorithms.vapo import VAPOAlgorithm, VAPOConfig


class TwoPaths(nn.Module):
    """Only the initial choice is trainable. Action zero starts the short answer."""

    def __init__(self):
        super().__init__()
        self.choice = nn.Parameter(torch.zeros(2))

    def forward(self, input_ids, attention_mask):
        batch, length = input_ids.shape
        first = self.choice.expand(batch, 1, 2)
        rest = first.new_zeros(batch, length - 1, 2)
        return dict(logits=torch.cat((first, rest), 1), values=first.new_zeros(batch, length))


def simulate(method, wrong_reward, long_reward, steps=8):
    net = TwoPaths()
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-5, weight_decay=0.0)
    settings = dict(n_epochs=1, entropy_coeff=0.0, learning_rate=2e-5)
    if method == "reinforce":
        algo = REINFORCEAlgorithm(net, optimizer=optimizer)
    elif method == "vapo":
        algo = VAPOAlgorithm(net, optimizer=optimizer, config=VAPOConfig(**settings))
    else:
        config = PPOConfig(**settings)
        if method == "ppo_terminal":
            configure_math("ppo", config)
        algo = PPOAlgorithm(net, optimizer=optimizer, config=config)
    ids = torch.zeros((2, 201), dtype=torch.long)
    ids[1, 1:] = 1
    mask = torch.ones_like(ids)
    mask[0, 4:] = 0
    labels = ids.masked_fill(~mask.bool(), -100)
    labels[:, 0] = -100
    batch = dict(input_ids=ids, attention_mask=mask, labels=labels, rewards=torch.tensor([wrong_reward, long_reward]))
    gradients = []
    net.choice.register_hook(lambda g: gradients.append(g[0].item()))
    for _ in range(steps):
        algo.train_on_rollout(batch)
    if not torch.isfinite(net.choice).all():
        raise RuntimeError("Nonfinite policy")
    return dict(first_short_gradient=gradients[0], short_log_odds_change=(net.choice[0] - net.choice[1]).item())


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    report = {
        name: {f"{r},{s}": simulate(name, r, s) for r, s in [(0.1, 0.0), (0.0, 0.0), (0.1, 1.0), (0.0, 1.0)]}
        for name in ["ppo", "ppo_terminal", "vapo", "reinforce"]
    }
    print(json.dumps(report, indent=2))
