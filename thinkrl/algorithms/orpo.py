"""
ThinkRL ORPO Algorithm
======================

ORPO (Odds Ratio Preference Optimization) combines supervised fine-tuning
with preference optimization in a single training objective.

Key features:
- No reference model required
- Combines SFT and preference optimization
- Uses odds ratio for preference modeling
- More memory efficient than DPO

Reference:
- ORPO: Monolithic Preference Optimization without Reference Model
- Hong et al., 2024

Author: EllanorAI
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from thinkrl.algorithms.base import BaseRLHFAlgorithm
from thinkrl.algorithms.policy_update import PolicyUpdate


@dataclass
class ORPOConfig:
    """Configuration for ORPO algorithm."""

    # Learning rate
    learning_rate: float = 1e-5

    # ORPO-specific parameters
    beta: float = 0.1  # Weight for odds ratio loss
    lambda_sft: float = 1.0  # Weight for SFT loss

    # Odds ratio computation
    odds_ratio_eps: float = 1e-10  # Epsilon for numerical stability

    # No reference model needed
    use_reference_model: bool = False

    # Training
    n_epochs: int = 1
    batch_size: int = 64
    gradient_accumulation_steps: int = 1

    # Label smoothing
    label_smoothing: float = 0.0

    # Gradient clipping
    clip_grad_norm: float = 1.0

    def __post_init__(self):
        if self.use_reference_model:
            raise ValueError("ORPO is reference-free")
        if self.beta < 0 or self.lambda_sft < 0 or self.beta + self.lambda_sft == 0:
            raise ValueError("At least one loss weight must be positive and neither can be negative")
        if not 0 < self.odds_ratio_eps < 1 or not 0 <= self.label_smoothing < 0.5:
            raise ValueError("Invalid odds ratio epsilon or label smoothing")
        if self.n_epochs < 1 or self.batch_size < 1 or self.learning_rate <= 0:
            raise ValueError("Epochs, batch size and learning rate must be positive")


class ORPOAlgorithm(BaseRLHFAlgorithm):
    """Hong et al. (2024), equations 3-7. https://arxiv.org/abs/2403.07691"""

    def __init__(self, policy_model, config=None, optimizer=None, **kwargs):
        cfg = config or ORPOConfig()
        super().__init__(
            policy_model=policy_model,
            optimizer=optimizer,
            learning_rate=cfg.learning_rate,
            clip_grad_norm=cfg.clip_grad_norm,
            **kwargs,
        )
        self.config = cfg
        if optimizer is None:
            self.optimizer.param_groups[0]["weight_decay"] = 0.0
        self.update = PolicyUpdate(policy_model, self.optimizer, cfg.gradient_accumulation_steps, cfg.clip_grad_norm)

    def compute_odds_ratio(self, chosen_logps, rejected_logps):
        """Return the log odds ratio. expm1 avoids cancellation near probability one."""

        def log_odds(logp):
            logp = logp.float()
            return logp - (-torch.expm1(logp)).clamp_min(self.config.odds_ratio_eps).log()

        return log_odds(chosen_logps) - log_odds(rejected_logps)

    def compute_loss(self, batch):
        def combine(key):
            return torch.cat([batch[f"{side}_{key}"] for side in ("chosen", "rejected")])

        ids, attention = combine("input_ids"), combine("attention_mask")
        labels = combine("labels").masked_fill(attention == 0, -100)
        lengths = (labels[:, 1:] != -100).sum(1)
        if (lengths == 0).any():
            raise ValueError("Each ORPO response must have a prediction target after truncation")
        outputs = self.policy_model(input_ids=ids, attention_mask=attention)
        sums = self.get_log_probs(outputs, labels).float().sum(1)
        chosen, rejected = (sums / lengths).chunk(2)
        sft = -chosen.mean()
        ratio = self.compute_odds_ratio(chosen, rejected)
        smooth = self.config.label_smoothing
        preference = -((1 - smooth) * F.logsigmoid(ratio) + smooth * F.logsigmoid(-ratio)).mean()
        return {
            "loss": self.config.lambda_sft * sft + self.config.beta * preference,
            "sft_loss": sft,
            "odds_ratio_loss": preference,
            "log_odds": ratio.mean(),
        }

    def compute_sft_loss(self, batch):
        return self.compute_loss(batch)["sft_loss"]

    def compute_odds_ratio_loss(self, batch):
        return self.compute_loss(batch)["odds_ratio_loss"]

    def training_step(self, batch):
        self.policy_model.train()
        metrics = self.compute_loss(batch)
        metrics["grad_norm"] = self.update.backward(metrics["loss"])
        return {k: float(v.detach()) if torch.is_tensor(v) else v for k, v in metrics.items()}


def create_orpo(
    policy_model,
    config: ORPOConfig | None = None,
    **kwargs,
) -> ORPOAlgorithm:
    """Factory function to create ORPO algorithm."""
    return ORPOAlgorithm(policy_model, config, **kwargs)


__all__ = ["ORPOConfig", "ORPOAlgorithm", "create_orpo"]
