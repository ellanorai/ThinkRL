"""
REINFORCE Algorithm Implementation
==================================

Classic REINFORCE (Monte Carlo Policy Gradient) algorithm for LLMs.

REINFORCE is the simplest policy gradient method:
- No value function (critic-free)
- Uses the episode return to weight each sampled action (Williams, 1992)
- High variance but unbiased gradients

Use cases:
- Baseline for comparing more sophisticated algorithms
- Simple reward-based fine-tuning
- When value function estimation is unreliable

Author: EllanorAI
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.optim import Optimizer

from thinkrl.algorithms.base import BaseRLHFAlgorithm
from thinkrl.algorithms.policy_update import step_policy
from thinkrl.models.loss import EntropyLoss
from thinkrl.utils.logging import get_logger


logger = get_logger(__name__)


@dataclass
class REINFORCEConfig:
    """Configuration for REINFORCE algorithm."""

    learning_rate: float = 1e-5

    # Baseline options
    baseline_type: str = "none"  # "none", "moving_average", "batch_mean"
    baseline_momentum: float = 0.99  # For moving average baseline

    # Regularization
    entropy_coeff: float = 0.0  # Entropy bonus coefficient
    kl_coeff: float = 0.0  # KL penalty coefficient (0 = disabled)

    # Training stability
    clip_grad_norm: float = 1.0
    normalize_returns: bool = False

    # Discount factor (usually 1.0 for episodic LLM tasks)
    gamma: float = 1.0

    def __post_init__(self):
        assert self.baseline_type in ["none", "moving_average", "batch_mean"]
        assert 0 <= self.baseline_momentum < 1


class REINFORCEAlgorithm(BaseRLHFAlgorithm):
    """
    REINFORCE (Monte Carlo Policy Gradient) for Language Models.

    The simplest policy gradient algorithm:
        grad J(theta) = E[grad log pi(a|s) * (R - b)]

    Where:
        - R is the total return (sum of rewards)
        - b is a baseline (reduces variance)

    This implementation supports:
        - Moving average baseline (running mean of returns)
        - Batch mean baseline (mean return in current batch)
        - No baseline (high variance, unbiased)
    """

    def __init__(
        self,
        policy_model: nn.Module,
        ref_model: nn.Module | None = None,
        optimizer: Optimizer | None = None,
        config: REINFORCEConfig | None = None,
        **kwargs,
    ):
        config = config or REINFORCEConfig()

        super().__init__(
            policy_model=policy_model,
            ref_model=ref_model,
            optimizer=optimizer,
            learning_rate=config.learning_rate,
            kl_coeff=config.kl_coeff,
            clip_grad_norm=config.clip_grad_norm,
            gamma=config.gamma,
            **kwargs,
        )

        self.config: REINFORCEConfig = config
        if optimizer is None:
            self.optimizer.param_groups[0]["weight_decay"] = 0.0

        # Moving average baseline state
        self._baseline_mean: float = 0.0
        self._baseline_initialized: bool = False

        # Initialize Loss Functions
        self.entropy_loss_fn = EntropyLoss(coef=config.entropy_coeff)

        logger.info(f"Initialized REINFORCE (baseline={config.baseline_type}, entropy_coeff={config.entropy_coeff})")

    def compute_returns(
        self,
        rewards: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute Monte Carlo returns (discounted cumulative rewards).

        For LLMs with sequence-level rewards, this typically means
        the reward is assigned to the final token and gamma=1.0,
        so returns = rewards for all response tokens.

        Args:
            rewards: Tensor of shape [B] (sequence-level) or [B, T] (token-level)
            attention_mask: Optional mask for valid positions

        Returns:
            Returns tensor with same shape as rewards
        """
        if rewards.dim() == 1:
            # Sequence-level rewards - return as-is
            return rewards

        # Token-level rewards - compute discounted returns
        batch_size, seq_len = rewards.shape
        returns = torch.zeros_like(rewards)

        # Backward pass to compute cumulative discounted returns
        running_return = torch.zeros(batch_size, device=rewards.device)
        for t in reversed(range(seq_len)):
            running_return = rewards[:, t] + self.config.gamma * running_return
            if attention_mask is not None:
                running_return = running_return.masked_fill(~attention_mask[:, t].bool(), 0)
            returns[:, t] = running_return

        return returns

    def compute_baseline(self, returns: torch.Tensor) -> torch.Tensor:
        """
        Compute baseline for variance reduction.

        Args:
            returns: Returns tensor [B] or [B, T]

        Returns:
            Baseline value (scalar or broadcastable tensor)
        """
        if self.config.baseline_type == "none":
            return torch.tensor(0.0, device=returns.device)

        # Flatten returns for computing statistics
        flat_returns = returns.view(-1)

        if self.config.baseline_type == "batch_mean":
            return flat_returns.mean()

        elif self.config.baseline_type == "moving_average":
            batch_mean = flat_returns.mean().item()

            if not self._baseline_initialized:
                self._baseline_mean = batch_mean
                self._baseline_initialized = True
            else:
                # Exponential moving average
                self._baseline_mean = (
                    self.config.baseline_momentum * self._baseline_mean
                    + (1 - self.config.baseline_momentum) * batch_mean
                )

            return torch.tensor(self._baseline_mean, device=returns.device)

        raise ValueError(f"Unknown baseline type: {self.config.baseline_type}")

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Compute REINFORCE loss.

        Loss = -E[log pi(a|s) * (R - b)] - entropy_coeff * H[pi] + kl_coeff * KL

        Args:
            batch: Dictionary containing:
                - input_ids: [B, T]
                - attention_mask: [B, T]
                - labels: [B, T] (with -100 for prompt tokens)
                - rewards: [B] (sequence-level) or [B, T] (token-level)

        Returns:
            Dictionary with loss and metrics
        """
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        rewards = batch["rewards"].float()

        device = input_ids.device

        # Forward pass
        self.policy_model.eval()
        outputs = self.policy_model(input_ids=input_ids, attention_mask=attention_mask)
        log_probs = self.get_log_probs(outputs, labels)

        token_mask = self.completion_mask(labels, attention_mask)
        returns = self.compute_returns(rewards, token_mask)
        valid = token_mask if returns.ndim == 2 else token_mask.any(dim=1)
        samples = returns[valid]
        baseline = returns.new_zeros(())
        if samples.numel():
            if self.config.baseline_type == "moving_average":
                baseline = returns.new_tensor(self._baseline_mean)
                self.compute_baseline(samples)
            else:
                baseline = self.compute_baseline(samples)
        advantages = (returns - baseline).detach()
        if self.config.normalize_returns:
            advantages = self.normalize_actions(advantages, valid)
        if advantages.dim() == 1:
            advantages = advantages.unsqueeze(1).expand_as(log_probs)
        # Sum over actions in an episode. Average over independent episodes.
        policy_loss = -(log_probs * advantages * token_mask).sum(1).mean()

        # Entropy bonus (encourages exploration), skipped entirely when the
        # coefficient is 0 -- EntropyLoss computes softmax unconditionally
        # regardless of coef, so this also avoids a crash on Actor's default
        # output, which has no full logits.
        self.entropy_loss_fn.coef = self.config.entropy_coeff
        if self.config.entropy_coeff != 0:
            if isinstance(outputs, tuple) and not isinstance(outputs, dict):
                # Actor's default forward returns only pre-computed log-probs (to
                # avoid materializing [B, S, V] when nothing needs it); EntropyLoss
                # needs the per-token distribution, not just the sampled token's
                # log-prob, so ask for the full output explicitly.
                _, full_output = self.policy_model(
                    input_ids=input_ids, attention_mask=attention_mask, return_output=True
                )
                logits = full_output.logits
            else:
                logits = outputs["logits"] if isinstance(outputs, dict) else outputs
            entropy_loss = self.entropy_loss_fn(logits[:, :-1], action_mask=token_mask[:, 1:])
        else:
            entropy_loss = torch.zeros((), device=device)
        # Note: EntropyLoss returns negative entropy (scalar loss), but we might want raw entropy for metric
        # Recalculating metric entropy or extracting it if EntropyLoss supports it
        # EntropyLoss returns -coeff * entropy.
        # entropy = -entropy_loss / coeff
        entropy = -entropy_loss / (self.config.entropy_coeff + 1e-8)

        # KL penalty (optional, for staying close to reference)
        kl_loss = torch.tensor(0.0, device=device)
        kl_div = torch.tensor(0.0, device=device)
        if self.config.kl_coeff > 0 and self.ref_model is not None:
            kl_div = self.compute_kl_penalty(batch)
            kl_loss = self.config.kl_coeff * kl_div

        total_loss = policy_loss + entropy_loss + kl_loss

        # Metrics
        with torch.no_grad():
            if rewards.dim() == 1:
                reward_mean = rewards.mean()
                reward_std = rewards.std() if rewards.numel() > 1 else torch.tensor(0.0)
            else:
                reward_mean = rewards[token_mask].mean()
                reward_std = rewards[token_mask].std() if token_mask.sum() > 1 else torch.tensor(0.0)

        return {
            "loss": total_loss,
            "policy_loss": policy_loss.detach(),
            "entropy": entropy.detach(),
            "entropy_loss": entropy_loss.detach(),
            "kl_div": kl_div.detach() if isinstance(kl_div, torch.Tensor) else kl_div,
            "kl_loss": kl_loss.detach(),
            "reward_mean": reward_mean,
            "reward_std": reward_std,
            "baseline": baseline.detach() if isinstance(baseline, torch.Tensor) else baseline,
            "advantage_mean": advantages[token_mask].mean() if token_mask.any() else torch.tensor(0.0),
        }

    def training_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """
        Execute single REINFORCE training step.

        Args:
            batch: Training batch with input_ids, attention_mask, labels, rewards

        Returns:
            Dictionary of metrics
        """
        self.policy_model.train()
        self.optimizer.zero_grad()

        loss_dict = self.compute_loss(batch)
        loss = loss_dict["loss"]

        loss.backward()

        grad_norm = step_policy(self.policy_model, self.optimizer, self.config.clip_grad_norm)

        # Sync weights if using vLLM
        if grad_norm and self.use_vllm and self.vllm_client:
            self.sync_vllm_weights()

        metrics = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in loss_dict.items()}
        metrics["grad_norm"] = grad_norm

        return metrics

    def train_on_rollout(self, rollout):
        return [self.training_step(rollout)]


def create_reinforce(
    policy_model: nn.Module,
    ref_model: nn.Module | None = None,
    optimizer: Optimizer | None = None,
    learning_rate: float = 1e-5,
    baseline_type: str = "none",
    entropy_coeff: float = 0.0,
    config: REINFORCEConfig | None = None,
    **kwargs,
) -> REINFORCEAlgorithm:
    """
    Factory function to create REINFORCE algorithm.

    Args:
        policy_model: The policy model to optimize
        ref_model: Optional reference model for KL penalty
        optimizer: Optional optimizer
        learning_rate: Learning rate
        baseline_type: Type of baseline ("none", "moving_average", "batch_mean")
        entropy_coeff: Entropy bonus coefficient
        config: Pre-built REINFORCEConfig. If given, learning_rate/baseline_type/
            entropy_coeff/kwargs are ignored.
        **kwargs: Additional config parameters, used only when config is None

    Returns:
        Configured REINFORCEAlgorithm
    """
    if config is None:
        config = REINFORCEConfig(
            learning_rate=learning_rate,
            baseline_type=baseline_type,
            entropy_coeff=entropy_coeff,
            **kwargs,
        )

    if optimizer is None:
        optimizer = torch.optim.AdamW(policy_model.parameters(), lr=config.learning_rate, weight_decay=0)

    return REINFORCEAlgorithm(
        policy_model=policy_model,
        ref_model=ref_model,
        optimizer=optimizer,
        config=config,
    )


__all__ = ["REINFORCEAlgorithm", "REINFORCEConfig", "create_reinforce"]
