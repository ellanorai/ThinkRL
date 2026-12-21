"""Sequence-level RLOO. Ahmadian et al. (2024), section 2.3, arXiv:2402.14740."""

import copy
from dataclasses import dataclass

import torch

from thinkrl.algorithms.base import BaseRLHFAlgorithm
from thinkrl.algorithms.policy_update import PolicyUpdate


@dataclass
class RLOOConfig:
    learning_rate: float = 1e-6
    kl_coeff: float = 0.05
    num_samples: int = 4
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    clip_grad_norm: float = 1.0

    def __post_init__(self):
        if self.num_samples < 2:
            raise ValueError("RLOO requires at least two samples per prompt")
        if self.kl_coeff < 0 or self.learning_rate <= 0 or self.batch_size < 1:
            raise ValueError("Invalid KL coefficient, learning rate or batch size")


class RLOOAlgorithm(BaseRLHFAlgorithm):
    """One on-policy update per rollout. The complete answer is one action."""

    def __init__(self, policy_model, config=None, ref_model=None, optimizer=None, **kwargs):
        cfg = config or RLOOConfig()
        if cfg.kl_coeff and ref_model is None:
            ref_model = copy.deepcopy(policy_model)
        if ref_model is policy_model:
            raise ValueError("The frozen reference must be separate from the policy")
        if ref_model is not None:
            ref_model.eval().requires_grad_(False)
        super().__init__(
            policy_model,
            ref_model=ref_model,
            optimizer=optimizer,
            learning_rate=cfg.learning_rate,
            kl_coeff=cfg.kl_coeff,
            clip_grad_norm=cfg.clip_grad_norm,
            **kwargs,
        )
        self.config = cfg
        if optimizer is None:
            self.optimizer.param_groups[0]["weight_decay"] = 0.0
        self.update = PolicyUpdate(policy_model, self.optimizer, cfg.gradient_accumulation_steps, cfg.clip_grad_norm)

    def compute_loo_baseline(self, rewards):
        k = self.config.num_samples
        if rewards.ndim != 1 or not rewards.numel() or rewards.numel() % k:
            raise ValueError("Expected complete prompt-major groups of scalar rewards")
        grouped = rewards.view(-1, k)
        # Subtract an anchor first to preserve exact ties for fractional rewards.
        anchor = grouped[:, :1]
        shifted = grouped - anchor
        return (anchor + (shifted.sum(1, keepdim=True) - shifted) / (k - 1)).flatten()

    def compute_loss(self, batch):
        labels = batch["labels"].masked_fill(batch["attention_mask"] == 0, -100)
        if not (labels[:, 1:] != -100).any(1).all():
            raise ValueError("Every sample needs a completion token")
        rewards = batch["rewards"].detach().float()
        if rewards.shape != (labels.size(0),) or not torch.isfinite(rewards).all():
            raise ValueError("Expected one finite reward per completion")

        def logp(model):
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            return self.get_log_probs(out, labels).float().sum(1)

        # Keep dropout disabled during both sampling and scoring. Gradients remain enabled.
        self.policy_model.eval()
        log_probs = logp(self.policy_model)
        with torch.no_grad():
            kl = log_probs - logp(self.ref_model) if self.config.kl_coeff else torch.zeros_like(rewards)
            returns = rewards - self.config.kl_coeff * kl
            advantages = returns - self.compute_loo_baseline(returns)
        return {
            "loss": -(log_probs * advantages).mean(),
            "reward_mean": rewards.mean(),
            "sampled_kl": kl.mean(),
            "advantage_abs": advantages.abs().mean(),
        }

    def training_step(self, batch):
        result = self.compute_loss(batch)
        norm = self.update.backward(result["loss"])
        return {**{k: v.item() for k, v in result.items()}, "grad_norm": norm}

    def train_on_rollout(self, rollout):
        return [self.training_step(rollout)]


def create_rloo(policy_model, config: RLOOConfig | None = None, **kwargs) -> RLOOAlgorithm:
    return RLOOAlgorithm(policy_model, config=config, **kwargs)


__all__ = ["RLOOConfig", "RLOOAlgorithm", "create_rloo"]
