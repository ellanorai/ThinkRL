"""
DAPO Algorithm Implementation (Fixed)
======================================

Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO) as described in
"DAPO: An Open-Source LLM Reinforcement Learning System at Scale".

Key innovations over GRPO/PPO:
    1. Clip-Higher: Asymmetric clipping (ε_low, ε_high) to encourage exploration
    2. Dynamic Sampling: Filter prompts with zero reward variance (proper implementation)
    3. Token-Level Loss: Aggregate by total tokens, not samples
    4. Overlong Reward Shaping: Soft penalty for excessive generation length

Fixes from original implementation:
    1. Proper dynamic sampling with over-sampling and filtering before training
    2. Multi-epoch training support with frozen old_log_probs from rollout
    3. Corrected clip diagnostics accounting for advantage sign
    4. Fixed method signature compatibility with BaseRLHFAlgorithm

Author: Archit Sood @ EllanorAI
"""

from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.optim import Optimizer

from thinkrl.algorithms.base import BaseRLHFAlgorithm
from thinkrl.models.loss import DAPOLoss, EntropyLoss
from thinkrl.utils.logging import get_logger


logger = get_logger(__name__)


@dataclass
class DAPOConfig:
    """Configuration for DAPO algorithm."""

    learning_rate: float = 1e-6
    epsilon_low: float = 0.2
    epsilon_high: float = 0.28
    group_size: int = 16
    beta: float = 0.0  # KL coefficient (0 = disabled, per DAPO paper)

    # Multi-epoch training (Algorithm 1: for iteration = 1, ..., μ)
    n_epochs: int = 1  # Number of optimization epochs per rollout

    # Dynamic sampling (WARNING: not DDP-safe, use False for distributed training)
    dynamic_sampling: bool = False  # Disabled by default for DDP safety
    min_batch_size: int = 256  # Minimum valid samples required (only if dynamic_sampling=True)
    max_sampling_attempts: int = 10  # Max over-sampling rounds (only if dynamic_sampling=True)

    # Overlong punishment
    use_overlong_punishment: bool = True
    max_len: int = 16384
    cache_len: int = 4096

    # Training stability
    clip_grad_norm: float = 1.0
    advantage_eps: float = 1e-8

    # Optional entropy bonus
    entropy_coeff: float = 0.0

    def __post_init__(self):
        assert self.epsilon_low > 0, "epsilon_low must be positive"
        assert self.epsilon_high >= self.epsilon_low, "epsilon_high >= epsilon_low"
        assert self.group_size >= 2, "group_size must be >= 2 for variance computation"
        assert self.cache_len > 0, "cache_len must be positive"
        assert self.max_len > self.cache_len, "max_len must exceed cache_len"
        assert self.n_epochs >= 1, "n_epochs must be >= 1"


class DynamicSamplingBuffer:
    """
    Buffer for dynamic sampling strategy (Section 3.2).

    Over-samples and filters prompts with accuracy = 0 or 1 (zero variance),
    keeping batch size constant with only effective gradient samples.

    WARNING: This class is NOT safe for DDP/distributed training!
    In multi-GPU setups, different GPUs may filter different amounts,
    causing batch size mismatches and DDP deadlocks.

    For distributed training, use DAPOAlgorithm with dynamic_sampling=False
    (the default now). Zero-variance groups will be masked in the loss instead.
    """

    def __init__(self, config: DAPOConfig):
        self.config = config
        self.buffer: list[dict[str, torch.Tensor]] = []
        self.total_sampled = 0
        self.total_filtered = 0

    def add_samples(
        self,
        samples: dict[str, torch.Tensor],
        rewards: torch.Tensor,
    ) -> int:
        """
        Add samples to buffer, filtering zero-variance groups.

        Args:
            samples: Batch of samples with input_ids, attention_mask, labels
            rewards: Per-sample rewards [B]

        Returns:
            Number of valid samples added
        """
        cfg = self.config
        batch_size = rewards.size(0)

        if batch_size % cfg.group_size != 0:
            raise ValueError(f"Batch size {batch_size} must be divisible by group_size {cfg.group_size}")

        num_groups = batch_size // cfg.group_size
        grouped_rewards = rewards.view(num_groups, cfg.group_size)

        # Compute variance per group
        group_std = grouped_rewards.std(dim=1, unbiased=False)
        valid_groups = group_std > cfg.advantage_eps

        self.total_sampled += num_groups
        self.total_filtered += (~valid_groups).sum().item()

        # Extract valid samples
        valid_count = 0
        for g in range(num_groups):
            if valid_groups[g]:
                start_idx = g * cfg.group_size
                end_idx = (g + 1) * cfg.group_size

                group_sample = {k: v[start_idx:end_idx].clone() for k, v in samples.items()}
                group_sample["rewards"] = rewards[start_idx:end_idx].clone()
                self.buffer.append(group_sample)
                valid_count += cfg.group_size

        return valid_count

    def is_ready(self) -> bool:
        """Check if buffer has enough samples for training."""
        return len(self.buffer) * self.config.group_size >= self.config.min_batch_size

    def get_batch(self, batch_size: int) -> dict[str, torch.Tensor] | None:
        """
        Extract a batch from buffer.

        Returns None if insufficient samples.
        """
        num_groups_needed = batch_size // self.config.group_size

        if len(self.buffer) < num_groups_needed:
            return None

        # Pop groups from buffer
        groups = [self.buffer.pop(0) for _ in range(num_groups_needed)]

        # Concatenate into batch
        batch = {}
        for key in groups[0].keys():
            batch[key] = torch.cat([g[key] for g in groups], dim=0)

        return batch

    def get_stats(self) -> dict[str, float]:
        """Return sampling statistics."""
        if self.total_sampled == 0:
            return {"filter_ratio": 0.0, "buffer_size": 0}

        return {
            "filter_ratio": self.total_filtered / self.total_sampled,
            "buffer_size": len(self.buffer) * self.config.group_size,
            "total_sampled": self.total_sampled,
            "total_filtered": self.total_filtered,
        }

    def clear(self):
        """Reset buffer state."""
        self.buffer.clear()
        self.total_sampled = 0
        self.total_filtered = 0


class DAPOAlgorithm(BaseRLHFAlgorithm):
    """
    Decoupled Clip and Dynamic Sampling Policy Optimization.

    Removes KL penalty, uses asymmetric clipping for exploration,
    filters zero-variance groups, and normalizes loss by total tokens.
    """

    def __init__(
        self,
        policy_model: nn.Module,
        ref_model: nn.Module | None = None,
        optimizer: Optimizer | None = None,
        config: DAPOConfig | None = None,
        **kwargs,
    ):
        config = config or DAPOConfig()

        super().__init__(
            policy_model=policy_model,
            ref_model=ref_model,
            optimizer=optimizer,
            learning_rate=config.learning_rate,
            kl_coeff=config.beta,
            clip_grad_norm=config.clip_grad_norm,
            **kwargs,
        )

        self.config: DAPOConfig = config
        self.sampling_buffer = DynamicSamplingBuffer(config)
        self._validate_model()

        # Initialize Loss Functions
        self.loss_fn = DAPOLoss(
            epsilon_low=config.epsilon_low,
            epsilon_high=config.epsilon_high,
        )
        self.entropy_loss_fn = EntropyLoss(coef=config.entropy_coeff)

    def _validate_model(self):
        """Ensure policy model has required interface."""
        if not hasattr(self.policy_model, "forward"):
            raise ValueError("policy_model must implement forward()")

    # get_log_probs is inherited. This class used to carry a private copy that repeated
    # the base implementation minus its Actor-tuple branch, and repeated the #84
    # misalignment with it, so fixing the base alone would have left DAPO behind.

    def compute_advantages(
        self,
        rewards: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute group-relative advantages (Equation 9).

        For DDP safety, instead of rejecting zero-variance groups, we return
        a validity mask. The loss function uses this mask to zero out gradients
        for invalid groups, keeping batch size constant across all GPUs.

        Args:
            rewards: Per-sample rewards [B] (R_i in paper notation)

        Returns:
            Tuple of:
                - advantages: Normalized advantages [B]
                - valid_mask: Boolean mask [B] indicating valid (non-zero variance) samples

        Raises:
            ValueError: If batch size is not divisible by group_size
        """
        cfg = self.config
        batch_size = rewards.size(0)

        if batch_size % cfg.group_size != 0:
            raise ValueError(
                f"Batch size {batch_size} is not divisible by group_size {cfg.group_size}. "
                f"Ensure data is batched in complete groups."
            )

        num_groups = batch_size // cfg.group_size

        # Reshape to groups: [num_groups, group_size]
        grouped = rewards.view(num_groups, cfg.group_size)

        # Group statistics (Equation 9: A_i,t = (R_i - mean) / std)
        mean = grouped.mean(dim=1, keepdim=True)
        std = grouped.std(dim=1, keepdim=True, unbiased=False)

        # Identify valid groups (non-zero variance) for masking
        # Shape: [num_groups, 1] -> broadcast to [num_groups, group_size]
        valid_groups = (std > cfg.advantage_eps).expand_as(grouped)

        # Safe normalization
        std_safe = std.clamp(min=cfg.advantage_eps)
        advantages = (grouped - mean) / std_safe

        # Flatten back to batch dimension
        return advantages.view(-1), valid_groups.reshape(-1)

    def compute_overlong_penalty(self, seq_lengths: torch.Tensor) -> torch.Tensor:
        """
        Soft overlong punishment (Equation 13).

        Penalty schedule:
            |y| <= L_max - L_cache      -> 0 (no penalty)
            L_max - L_cache < |y| <= L_max -> linear ramp to -1
            |y| > L_max                 -> -1 (full penalty)
        """
        cfg = self.config
        penalties = torch.zeros_like(seq_lengths, dtype=torch.float32)

        soft_start = cfg.max_len - cfg.cache_len

        # Linear penalty in buffer zone: (L_max - L_cache - |y|) / L_cache
        in_buffer = (seq_lengths > soft_start) & (seq_lengths <= cfg.max_len)
        if in_buffer.any():
            penalties[in_buffer] = (soft_start - seq_lengths[in_buffer].float()) / cfg.cache_len

        # Full penalty beyond max
        over_max = seq_lengths > cfg.max_len
        if over_max.any():
            penalties[over_max] = -1.0

        return penalties

    @torch.no_grad()
    def compute_rollout_log_probs(
        self,
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute log probs for rollout (frozen for all epochs).

        This implements the θ_old in Algorithm 1, which stays fixed
        across all μ optimization iterations.
        """
        self.policy_model.eval()

        outputs = self.policy_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )

        return self.get_log_probs(outputs, batch["labels"])

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """
        Compute DAPO policy gradient loss (Equation 12).

        Args:
            batch: Training batch containing input_ids, labels, rewards.
                   Must also contain 'old_log_probs' injected by training_step.
        """
        cfg = self.config
        device = batch["input_ids"].device

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        rewards = batch["rewards"].float()

        # Retrieve old_log_probs from batch (injected by training_step)
        if "old_log_probs" not in batch:
            raise ValueError("old_log_probs not found in batch. Ensure training_step is called correctly.")
        old_log_probs = batch["old_log_probs"]

        # Forward pass with current policy
        self.policy_model.train()
        outputs = self.policy_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        log_probs = self.get_log_probs(outputs, labels)

        # Apply overlong punishment
        if cfg.use_overlong_punishment:
            seq_lengths = attention_mask.sum(dim=-1)
            penalties = self.compute_overlong_penalty(seq_lengths)
            rewards = rewards + penalties.to(device)

        # Compute advantages and validity mask (for DDP-safe masking)
        advantages, valid_mask = self.compute_advantages(rewards)

        # Token mask: only compute loss on target tokens
        token_mask = labels != -100

        # Combine token mask with sample validity mask for DDP safety
        # valid_mask is [B], expand to [B, S] to match token_mask
        valid_mask_expanded = valid_mask.unsqueeze(1).expand_as(token_mask)
        combined_mask = token_mask & valid_mask_expanded

        # Broadcast advantages to token level [B] -> [B, S]
        # We need this for DAPOLoss call above and diagnostics
        adv_expanded = advantages.unsqueeze(1).expand_as(log_probs)

        # Compute Policy Loss using DAPOLoss
        policy_loss, metrics_loss = self.loss_fn(
            log_probs=log_probs,
            old_log_probs=old_log_probs,
            advantages=adv_expanded,
            action_mask=combined_mask,
        )

        # Optional entropy bonus, skipped entirely when the coefficient is 0 --
        # EntropyLoss computes softmax unconditionally regardless of coef, so this
        # also avoids a crash on Actor's default output, which has no full logits.
        if cfg.entropy_coeff != 0:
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
            entropy_loss = self.entropy_loss_fn(logits, action_mask=combined_mask)
        else:
            entropy_loss = torch.zeros((), device=device)
        # DAPOLoss and EntropyLoss return means over valid tokens.

        total_loss = policy_loss + entropy_loss

        # Diagnostics
        with torch.no_grad():
            ratio = torch.exp(log_probs - old_log_probs)  # Recompute for diagnostics
            metrics = self._compute_diagnostics(
                ratio=ratio,
                log_probs=log_probs,
                old_log_probs=old_log_probs,
                advantages=adv_expanded,
                token_mask=combined_mask,  # Use combined mask for accurate metrics
                rewards=rewards,
            )
            # Track how many samples were masked due to zero variance
            num_groups = rewards.size(0) // cfg.group_size
            num_valid_groups = valid_mask.view(num_groups, cfg.group_size)[:, 0].sum()
            metrics["masked_group_ratio"] = 1.0 - (num_valid_groups.float() / num_groups)

        return {
            "loss": total_loss,
            "policy_loss": policy_loss.detach(),
            "entropy_loss": entropy_loss.detach(),
            **metrics,
        }

    def _compute_diagnostics(
        self,
        ratio: torch.Tensor,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        token_mask: torch.Tensor,
        rewards: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Compute training diagnostics with correct clip fraction accounting.

        FIX: Clip activation depends on advantage sign:
        - When A > 0 (increase prob): high clip activates if ratio > 1 + ε_high
        - When A < 0 (decrease prob): low clip activates if ratio < 1 - ε_low

        The asymmetric clipping means we care about different bounds
        depending on the direction of the policy update.
        """
        cfg = self.config

        # Masks for advantage direction
        positive_adv = advantages > 0
        negative_adv = advantages < 0

        # Clipping conditions (accounting for advantage sign)
        # High clip: trying to increase prob (A > 0) but ratio exceeds upper bound
        clipped_high = (ratio > (1.0 + cfg.epsilon_high)) & positive_adv

        # Low clip: trying to decrease prob (A < 0) but ratio below lower bound
        clipped_low = (ratio < (1.0 - cfg.epsilon_low)) & negative_adv

        # Combined clip mask
        clipped = clipped_high | clipped_low

        # Compute fractions over valid tokens
        valid_tokens = token_mask.sum().float().clamp(min=1.0)
        clip_frac = clipped[token_mask].float().sum() / valid_tokens
        clip_frac_high = clipped_high[token_mask].float().sum() / valid_tokens
        clip_frac_low = clipped_low[token_mask].float().sum() / valid_tokens

        # Approximate KL divergence: E[r - 1 - log(r)]
        log_ratio = log_probs - old_log_probs
        approx_kl = (ratio - 1 - log_ratio)[token_mask].sum() / valid_tokens

        # Advantage statistics (per-sample, not per-token)
        sample_advantages = advantages[:, 0]  # First token has the sample advantage

        # Ratio statistics for monitoring
        ratio_masked = ratio[token_mask]
        num_valid_tokens = ratio_masked.numel()
        if not num_valid_tokens:
            # No action was selected. Report the neutral policy ratio and zero spread.
            ratio_masked = ratio.new_ones(1)

        return {
            "valid_tokens": token_mask.sum(),
            "clip_frac": clip_frac,
            "clip_frac_high": clip_frac_high,
            "clip_frac_low": clip_frac_low,
            "approx_kl": approx_kl,
            "advantage_mean": sample_advantages.mean(),
            "advantage_std": sample_advantages.std() if sample_advantages.numel() > 1 else torch.tensor(0.0),
            "reward_mean": rewards.mean(),
            "reward_std": rewards.std() if rewards.numel() > 1 else torch.tensor(0.0),
            "ratio_mean": ratio_masked.mean(),
            "ratio_std": ratio_masked.std() if num_valid_tokens > 1 else ratio.new_zeros(()),
            "ratio_max": ratio_masked.max(),
            "ratio_min": ratio_masked.min(),
        }

    def training_step(
        self,
        batch: dict[str, torch.Tensor],
        old_log_probs: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """
        Execute single training step.

        Args:
            batch: Training batch
            old_log_probs: Pre-computed log probs from rollout (required for multi-epoch)
        """
        # Compute old_log_probs if not provided (single epoch case)
        if old_log_probs is None:
            old_log_probs = self.compute_rollout_log_probs(batch)

        # Inject old_log_probs into batch for compute_loss to find it
        # This fixes the signature mismatch with BaseRLHFAlgorithm
        batch["old_log_probs"] = old_log_probs

        self.policy_model.train()
        self.optimizer.zero_grad()

        loss_dict = self.compute_loss(batch)
        loss = loss_dict["loss"]

        # All DDP ranks must participate if any rank has valid tokens. Even
        # zero gradients would let AdamW momentum and weight decay move the policy.
        valid_tokens = loss_dict["valid_tokens"].clone()
        if self.is_distributed:
            dist.all_reduce(valid_tokens, op=dist.ReduceOp.SUM)
        if not valid_tokens.item():
            if self.is_distributed:
                loss.backward()  # Complete DDP reduction before the next forward.
            metrics = {key: value.item() for key, value in loss_dict.items()}
            return {**metrics, "grad_norm": 0.0, "skipped": 1.0}

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.policy_model.parameters(),
            self.config.clip_grad_norm,
        )
        self.optimizer.step()

        # Sync to inference engine if applicable
        if hasattr(self, "use_vllm") and self.use_vllm:
            self.sync_vllm_weights()

        # Convert to Python floats for logging
        metrics = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in loss_dict.items()}
        metrics["grad_norm"] = grad_norm.item()
        metrics["skipped"] = 0.0

        return metrics

    def train_on_rollout(
        self,
        batch: dict[str, torch.Tensor],
        sample_fn=None,
    ) -> list[dict[str, float]]:
        """
        Multi-epoch training on a single rollout batch (Algorithm 1, lines 10-11).

        Computes old_log_probs once and reuses across all epochs.

        Args:
            batch: Rollout batch with input_ids, attention_mask, labels, rewards
            sample_fn: Required when config.dynamic_sampling is set. Callable returning
                (samples_dict, rewards_tensor); it is re-invoked until enough groups with
                non-zero reward variance have been collected (Section 3.2).

        Returns:
            List of metrics dicts, one per epoch
        """
        if self.config.dynamic_sampling:
            batch = self._resample_batch(batch, sample_fn)

        # Use pre-computed old_log_probs if available (e.g. from vLLM),
        # otherwise compute via forward pass (θ_old frozen)
        if "old_log_probs" in batch:
            old_log_probs = batch["old_log_probs"]
        else:
            old_log_probs = self.compute_rollout_log_probs(batch)

        all_metrics = []
        for epoch in range(self.config.n_epochs):
            # Pass old_log_probs to training_step which will inject it into batch
            metrics = self.training_step(batch, old_log_probs)
            metrics["epoch"] = epoch
            all_metrics.append(metrics)

            if metrics.get("skipped"):
                break

            # Optional: early stopping if KL too high
            if metrics.get("approx_kl", 0) > 0.1:
                logger.warning(f"KL divergence too high ({metrics['approx_kl']:.4f}), stopping early")
                break

        return all_metrics

    def _resample_batch(
        self,
        batch: dict[str, torch.Tensor],
        sample_fn,
    ) -> dict[str, torch.Tensor]:
        """Replace the supplied batch with one collected under dynamic sampling."""
        if dist.is_available() and dist.is_initialized():
            raise RuntimeError(
                "dynamic_sampling is not safe under distributed training: ranks would "
                "resample independently and desynchronise. Set dynamic_sampling=False."
            )
        if sample_fn is None:
            raise ValueError(
                "dynamic_sampling=True requires a sample_fn so groups with zero reward "
                "variance can be replaced. Pass sample_fn to train_on_rollout, or set "
                "dynamic_sampling=False to train on the batch as given."
            )

        resampled = self.process_rollout_with_dynamic_sampling(
            sample_fn=sample_fn,
            batch_size=batch["rewards"].size(0),
        )
        if resampled is None:
            raise RuntimeError(
                f"Dynamic sampling could not collect {batch['rewards'].size(0)} samples with "
                f"non-zero reward variance in {self.config.max_sampling_attempts} attempts."
            )
        return resampled

    def process_rollout_with_dynamic_sampling(
        self,
        sample_fn,
        batch_size: int,
    ) -> dict[str, torch.Tensor] | None:
        """
        Implements proper dynamic sampling (Section 3.2).

        Over-samples until we have enough valid (non-zero-variance) groups,
        then returns a fixed-size batch.

        Args:
            sample_fn: Callable that returns (samples_dict, rewards_tensor)
            batch_size: Target batch size

        Returns:
            Batch with exactly batch_size samples, all with effective gradients
        """
        cfg = self.config
        self.sampling_buffer.clear()

        for attempt in range(cfg.max_sampling_attempts):
            # Sample a batch
            samples, rewards = sample_fn()

            # Add to buffer (filters zero-variance groups)
            valid_added = self.sampling_buffer.add_samples(samples, rewards)

            logger.debug(
                f"Sampling attempt {attempt + 1}: added {valid_added} valid samples, "
                f"buffer size: {self.sampling_buffer.get_stats()['buffer_size']}"
            )

            # Check if we have enough
            batch = self.sampling_buffer.get_batch(batch_size)
            if batch is not None:
                stats = self.sampling_buffer.get_stats()
                logger.info(
                    f"Dynamic sampling complete: filter_ratio={stats['filter_ratio']:.2%}, "
                    f"total_sampled={stats['total_sampled']}"
                )
                return batch

        # Failed to collect enough samples
        logger.warning(
            f"Failed to collect {batch_size} valid samples after "
            f"{cfg.max_sampling_attempts} attempts. "
            f"Buffer has {self.sampling_buffer.get_stats()['buffer_size']} samples."
        )
        return None


# Convenience function for creating configured DAPO
def create_dapo(
    policy_model: nn.Module,
    ref_model: nn.Module | None = None,
    optimizer: Optimizer | None = None,
    learning_rate: float = 1e-6,
    epsilon_low: float = 0.2,
    epsilon_high: float = 0.28,
    group_size: int = 16,
    n_epochs: int = 1,
    config: DAPOConfig | None = None,
    **kwargs,
) -> DAPOAlgorithm:
    """Factory function for DAPO with common defaults.

    config: Pre-built DAPOConfig. If given, learning_rate/epsilon_low/
        epsilon_high/group_size/n_epochs/kwargs are ignored.
    """
    if config is None:
        config = DAPOConfig(
            learning_rate=learning_rate,
            epsilon_low=epsilon_low,
            epsilon_high=epsilon_high,
            group_size=group_size,
            n_epochs=n_epochs,
            **kwargs,
        )

    if optimizer is None:
        optimizer = torch.optim.AdamW(
            policy_model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.01,
        )

    return DAPOAlgorithm(
        policy_model=policy_model,
        ref_model=ref_model,
        optimizer=optimizer,
        config=config,
    )
