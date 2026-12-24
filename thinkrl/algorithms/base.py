"""
ThinkRL Base Algorithm
======================

Abstract base class for RLHF algorithms providing:
- Common functionality and interfaces
- vLLM integration for high-throughput generation
- Distributed training support (DDP/FSDP)
- Reward processing and advantage computation
- KL divergence computation
- Metrics tracking and logging

All RLHF algorithms (PPO, VAPO, DAPO, GRPO, etc.) inherit from this base class.

Author: Archit Sood @ EllanorAI
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.optim import Optimizer

from thinkrl.training.mixed_precision import check_optimizable_dtype
from thinkrl.utils.logging import get_logger
from thinkrl.utils.metrics import (
    MetricsTracker,
    compute_advantages,
    compute_kl_divergence,
    compute_reward,
)


# Optional vLLM integration
if TYPE_CHECKING:
    from thinkrl.integration.vllm_client import VLLMClient

    _VLLM_AVAILABLE = True
else:
    try:
        from thinkrl.integration.vllm_client import VLLMClient

        _VLLM_AVAILABLE = True
    except ImportError:
        VLLMClient = None
        _VLLM_AVAILABLE = False

logger = get_logger(__name__)


class BaseRLHFAlgorithm(ABC):
    """
    Abstract base class for RLHF algorithms.

    This class provides the common infrastructure needed by all RLHF algorithms:
    - Policy and reference model management
    - Optimizer configuration
    - KL divergence computation from reference policy
    - Reward normalization and processing
    - Integration with vLLM for efficient generation
    - Distributed training utilities
    - Metrics tracking

    Subclasses must implement:
        - compute_loss(): Algorithm-specific loss computation
        - training_step(): Complete training step with gradient updates

    Optional methods (algorithm-specific):
        - compute_gae_advantages(): GAE for actor-critic (PPO). Not used by GRPO/DAPO.
        - get_log_probs(): Default implementation handles causal LM. Override if needed.

    Note on gamma/lambda_ parameters:
        These are used for GAE computation in actor-critic algorithms (PPO).
        Group-relative algorithms (GRPO, DAPO) ignore these and compute
        advantages by normalizing within sample groups.
    """

    def __init__(
        self,
        policy_model: nn.Module,
        ref_model: nn.Module | None = None,
        optimizer: Optimizer | None = None,
        learning_rate: float = 1e-5,
        kl_coeff: float = 0.1,
        gamma: float = 0.99,
        lambda_: float = 0.95,
        normalize_rewards: bool = True,
        normalize_advantages: bool = True,
        clip_grad_norm: float = 1.0,
        use_vllm: bool = False,
        vllm_url: str = "http://localhost:8000",
        vllm_bridge_port: int = 51216,
        tokenizer: Any | None = None,
        **kwargs,
    ):
        """
        Initialize the base RLHF algorithm.

        Args:
            policy_model: The policy model to train
            ref_model: Reference model for KL divergence (optional)
            optimizer: Optimizer for policy model
            learning_rate: Learning rate for optimizer
            kl_coeff: Coefficient for KL divergence penalty
            gamma: Discount factor for returns
            lambda_: GAE lambda parameter
            normalize_rewards: Whether to normalize rewards
            normalize_advantages: Whether to normalize advantages
            clip_grad_norm: Maximum gradient norm for clipping
            use_vllm: Whether to use vLLM for generation
            vllm_url: URL of vLLM server
            vllm_bridge_port: Port for NCCL weight synchronization bridge
            **kwargs: Additional algorithm-specific hyperparameters
        """
        self.policy_model = policy_model
        self.ref_model = ref_model
        self.tokenizer = tokenizer

        # Hyperparameters
        self.learning_rate = learning_rate
        self.kl_coeff = kl_coeff
        self.gamma = gamma
        self.lambda_ = lambda_
        self.normalize_rewards = normalize_rewards
        self.normalize_advantages = normalize_advantages
        self.clip_grad_norm = clip_grad_norm

        # Optimizer
        if optimizer is None:
            # An Adam-family optimizer cannot update float16 weights in place: eps
            # underflows to zero and the first step produces nan while the loss still
            # looks finite. Fail here rather than after the damage.
            check_optimizable_dtype(policy_model)
            self.optimizer = torch.optim.AdamW(policy_model.parameters(), lr=learning_rate)
        else:
            self.optimizer = optimizer

        # Distributed training
        self.is_distributed = dist.is_available() and dist.is_initialized()
        self.world_size = dist.get_world_size() if self.is_distributed else 1
        self.rank = dist.get_rank() if self.is_distributed else 0
        self.is_main_process = self.rank == 0

        # vLLM integration
        self.use_vllm = use_vllm
        self.vllm_client: VLLMClient | None = None
        if use_vllm:
            if not _VLLM_AVAILABLE:
                raise ImportError("vLLM is required for generation. Install with: pip install vllm")
            # Ensure VLLMClient is not None before instantiation
            if self.is_main_process and VLLMClient is not None:
                self.vllm_client = VLLMClient(url=vllm_url, group_port=vllm_bridge_port)
                logger.info(f"Initialized vLLM client: {vllm_url}")

        # Metrics tracking
        self.metrics_tracker = MetricsTracker()

        # Store additional kwargs
        self.config = kwargs

        logger.info(
            f"Initialized {self.__class__.__name__} "
            f"(lr={learning_rate}, kl_coeff={kl_coeff}, "
            f"distributed={self.is_distributed}, vllm={use_vllm})"
        )

    def to(self, device: torch.device | str) -> BaseRLHFAlgorithm:
        """
        Move the algorithm's models to the specified device.
        """
        # Moving an initialized module to CUDA can replace its Parameter objects.
        # Keep every optimizer attached to the parameters used in the forward pass.
        for model_name, optimizer_name in (
            ("policy_model", "optimizer"),
            ("value_model", "value_optimizer"),
            ("prm_model", "prm_optimizer"),
            ("cfn", "cfn_optimizer"),
        ):
            model = getattr(self, model_name, None)
            if model is None:
                continue
            optimizer = getattr(self, optimizer_name, None)
            before = list(model.parameters())
            model.to(device)
            if optimizer is None:
                continue
            moved = {old: new for old, new in zip(before, model.parameters(), strict=True) if old is not new}
            if moved:
                state = optimizer.state_dict() if optimizer.state else None
                for group in optimizer.param_groups:
                    group["params"] = [moved.get(p, p) for p in group["params"]]
                if state is not None:
                    optimizer.load_state_dict(state)
        if self.ref_model is not None:
            self.ref_model.to(device)
        return self

    @abstractmethod
    def compute_loss(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Compute the algorithm-specific loss.
        """
        pass

    @abstractmethod
    def training_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """
        Perform a single training step.
        """
        pass

    def compute_kl_penalty(self, batch: dict[str, torch.Tensor], reduction: str = "mean") -> torch.Tensor:
        """
        Compute KL divergence penalty from reference model.
        """
        if "ref_log_probs" not in batch:
            # Compute reference log probs if not provided
            if self.ref_model is None:
                logger.warning("No reference model available for KL penalty, returning 0")
                return torch.tensor(0.0, device=batch["input_ids"].device)

            with torch.no_grad():
                ref_outputs = self.ref_model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
                ref_log_probs = self.get_log_probs(ref_outputs, batch["labels"])
        else:
            ref_log_probs = batch["ref_log_probs"]

        # Get policy log probs
        policy_outputs = self.policy_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        policy_log_probs = self.get_log_probs(policy_outputs, batch["labels"])

        # Compute KL divergence
        kl_div = compute_kl_divergence(policy_log_probs, ref_log_probs, reduction)

        return kl_div

    def process_rewards(self, rewards: torch.Tensor, normalize: bool | None = None) -> torch.Tensor:
        """
        Process and optionally normalize rewards.
        """
        should_normalize = normalize if normalize is not None else self.normalize_rewards
        return compute_reward(rewards, normalize=should_normalize)

    def compute_gae_advantages(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        normalize: bool | None = None,
        action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute Generalized Advantage Estimation (GAE).

        Note: This is primarily used by PPO and other actor-critic algorithms.
        Group-relative algorithms (GRPO, DAPO) use their own advantage computation
        that normalizes within sample groups instead.

        Args:
            rewards: Reward tensor [B, T] or [B]
            values: Value estimates from critic [B, T] or [B]
            normalize: Whether to normalize advantages (defaults to self.normalize_advantages)
            action_mask: Optional [B, T] mask marking real tokens; padding positions are
                excluded from the recursion and from the normalization statistics

        Returns:
            GAE advantages tensor
        """
        should_normalize = normalize if normalize is not None else self.normalize_advantages
        return compute_advantages(
            rewards=rewards,
            values=values,
            gamma=self.gamma,
            lambda_=self.lambda_,
            normalize=should_normalize,
            action_mask=action_mask,
        )

    def get_log_probs(
        self,
        outputs: dict[str, torch.Tensor] | torch.Tensor | tuple,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract per-token log probabilities for causal language models.

        Handles the causal shift (logits[t] predicts labels[t+1]) and properly
        masks positions where labels == -100.

        Args:
            outputs: Model outputs (dict with 'logits', raw logits tensor, or Actor pre-computed tuple)
            labels: Target token IDs [B, S], with -100 for masked positions

        Returns:
            Log probabilities [B, S] aligned with ``labels``: index ``t`` holds
            ``log p(labels[t])``, and 0.0 sits at masked positions and at index 0, which
            no logit predicts.

        The pad column is prepended rather than appended, which is what makes the
        alignment hold. Appending it left index ``t`` holding ``log p(labels[t+1])``,
        while every caller masks this result with ``(labels != -100)``, unshifted. That
        combination dropped the first generated token and counted the pad zero in its
        place; on a four-token completion the masked mean was out by 29 percent. See #84.
        """
        if isinstance(outputs, tuple):
            if outputs[0].dim() == 2:
                # It's an Actor model emitting pre-computed gathered_log_probs [B, S-1]
                token_log_probs = outputs[0]
                padding = torch.zeros(
                    token_log_probs.size(0), 1, device=token_log_probs.device, dtype=token_log_probs.dtype
                )
                return torch.cat([padding, token_log_probs], dim=1).masked_fill(labels == -100, 0.0)
            else:
                # HuggingFace raw tuple fallback
                logits = outputs[0]
        elif isinstance(outputs, dict):
            logits = outputs["logits"]
        else:
            logits = outputs

        # Causal shift: logits[t] predicts token at t+1
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        log_probs = torch.log_softmax(shift_logits, dim=-1)

        # Replace -100 with 0 for gathering (will be masked out later)
        gather_labels = shift_labels.clone()
        gather_labels[gather_labels == -100] = 0

        # Gather log probs of target tokens
        token_log_probs = torch.gather(log_probs, dim=-1, index=gather_labels.unsqueeze(-1)).squeeze(-1)

        # Mask out positions where label was -100 (use multiplication for gradient safety)
        token_log_probs = token_log_probs * (shift_labels != -100).float()

        # Prepend to maintain original sequence length [B, S] while keeping index t on
        # labels[t]; see the note in the docstring.
        padding = torch.zeros(token_log_probs.size(0), 1, device=token_log_probs.device, dtype=token_log_probs.dtype)
        return torch.cat([padding, token_log_probs], dim=1)

    def entropy_logits(self, outputs, input_ids, attention_mask):
        if isinstance(outputs, tuple):
            if outputs[0].ndim == 3:
                return outputs[0]
            _, outputs = self.policy_model(input_ids=input_ids, attention_mask=attention_mask, return_output=True)
        return outputs["logits"] if isinstance(outputs, dict) else getattr(outputs, "logits", outputs)

    @staticmethod
    def completion_mask(labels, attention_mask):
        mask = labels.ne(-100) & attention_mask.bool()
        mask[:, 0] = False
        return mask

    @staticmethod
    def action_rewards(rewards, mask):
        """Put each terminal score on the last action, including with left padding."""
        if rewards.ndim == 1:
            positions = torch.arange(mask.size(1), device=mask.device)
            last = (positions * mask).amax(1, keepdim=True)
            rewards = rewards.new_zeros(mask.shape).scatter_(1, last, rewards[:, None])
        return rewards.masked_fill(~mask, 0)

    @staticmethod
    def has_reward_variance(rewards: torch.Tensor, mask: torch.Tensor) -> bool:
        """Return False when all valid outcomes are tied (whitening would amplify critic noise)."""
        if rewards.ndim == 1:
            return bool(rewards.numel() > 1 and rewards.max() > rewards.min())
        valid = rewards[mask]
        return bool(valid.numel() > 1 and valid.max() > valid.min())

    @staticmethod
    def normalize_actions(values, mask):
        valid = values[mask].float()
        if valid.numel() > 1:
            values = (values.float() - valid.mean()) / valid.std(unbiased=False).clamp_min(1e-8)
        return values.masked_fill(~mask, 0)

    def align_values_to_log_probs(self, values: torch.Tensor, log_probs: torch.Tensor) -> torch.Tensor:
        """
        Pad or trim a value tensor to the sequence length `get_log_probs` returns.

        `Critic.forward` drops the last token (`hidden_states[:, :-1, :]`, no action
        follows the final token so no value is defined for it), returning `[B, T-1]`
        while log probabilities have a leading zero. Value t-1 predicts action t.
        Full-width inputs are already action-aligned.
        """
        target_len = log_probs.shape[-1]
        if values.shape[-1] < target_len:
            return torch.nn.functional.pad(values, (target_len - values.shape[-1], 0))
        return values[:, :target_len]

    def generate_rollouts(
        self,
        prompts: list[str],
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 50,
        do_sample: bool = True,
        num_return_sequences: int = 1,
        return_logprobs: bool = True,
        **generation_kwargs,
    ) -> dict[str, Any]:
        """
        Generate text completions using vLLM (if enabled) or policy model.

        Args:
            prompts: List of prompt strings
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            do_sample: Whether to sample (vs greedy)
            num_return_sequences: Number of sequences per prompt
            return_logprobs: If True, return log probabilities (avoids double forward pass)
            **generation_kwargs: Additional generation parameters

        Returns:
            Dict containing:
                - "text": List of generated text strings
                - "token_ids": List of token ID lists (when return_logprobs=True and vLLM)
                - "log_probs": List of log probability lists (when return_logprobs=True and vLLM)

        Note:
            When using vLLM with return_logprobs=True, the log_probs are computed
            during generation, eliminating the need for compute_rollout_log_probs().
            This effectively doubles training throughput for large models.
        """
        # Assign to distinct local variable for strict type narrowing
        client = self.vllm_client

        if self.use_vllm and client is not None:
            if self.is_main_process:
                logger.debug(f"Generating {len(prompts)} rollouts via vLLM")

                generation_params = {
                    "max_tokens": max_new_tokens,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "n": num_return_sequences,
                    **generation_kwargs,
                }

                result = client.generate(prompts, generation_params, return_logprobs=return_logprobs)
                return result
            else:
                return {"text": [], "token_ids": [], "log_probs": []}
        else:
            # Fallback to policy model (no log_probs available inline)
            texts = self._generate_with_policy_model(
                prompts=prompts,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                num_return_sequences=num_return_sequences,
                **generation_kwargs,
            )
            return {"text": texts, "token_ids": [], "log_probs": []}

    def _generate_with_policy_model(
        self,
        prompts: list[str],
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 50,
        do_sample: bool = True,
        num_return_sequences: int = 1,
        **generation_kwargs,
    ) -> list[str]:
        """
        Generate using the policy model directly (fallback when vLLM not used).
        """
        if self.tokenizer is None:
            raise ValueError(
                "Direct policy model generation requires a tokenizer to be passed to the algorithm's constructor. "
                "Either enable vLLM (use_vllm=True) or provide a 'tokenizer' argument."
            )

        keep_eos = generation_kwargs.pop("keep_eos", False)
        generator = generation_kwargs.pop("generation_model", self.policy_model)
        device = next(generator.parameters()).device

        # Tokenize prompts
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)

        # Generation kwargs cleanup (vLLM specific keys)
        if "n" in generation_kwargs:
            del generation_kwargs["n"]

        # Cast to Any to satisfy Pylance that this model has a 'generate' method
        policy_model = cast(Any, generator)

        with torch.no_grad():
            outputs = policy_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                num_return_sequences=num_return_sequences,
                pad_token_id=self.tokenizer.pad_token_id,
                **generation_kwargs,
            )

        # Decode only the new tokens
        # outputs contains [input_ids + generated_ids]
        input_length = inputs["input_ids"].shape[1]
        generated_tokens = outputs[:, input_length:]

        if keep_eos and self.tokenizer.eos_token_id is not None:
            # Keep the sampled stop action, excluding any padding after it.
            eos = self.tokenizer.eos_token_id
            rows = generated_tokens.tolist()
            return self.tokenizer.batch_decode(
                [row[: row.index(eos) + 1] if eos in row else row for row in rows],
                skip_special_tokens=False,
            )
        texts = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

        return texts

    def sync_vllm_weights(self):
        """
        Synchronize policy model weights to vLLM server.
        """
        # Assign to distinct local variable for strict type narrowing
        client = self.vllm_client
        if self.use_vllm and client is not None and self.is_main_process:
            logger.debug("Syncing weights to vLLM server")
            client.update_model_weights(self.policy_model)

    def init_vllm_weight_sync(self, device: torch.device):
        """
        Initialize the NCCL bridge for vLLM weight synchronization.
        """
        # Assign to distinct local variable for strict type narrowing
        client = self.vllm_client
        if self.use_vllm and client is not None and self.is_main_process:
            logger.info("Initializing vLLM weight sync bridge")
            client.init_weight_sync(device)

    def get_metrics(self) -> dict[str, float]:
        """
        Get current training metrics.
        Ensures the return type is always a dictionary, even if tracker returns int/float.
        """
        metrics = self.metrics_tracker.get_average()

        if isinstance(metrics, dict):
            return metrics

        # If metrics is an int (likely 0) or float, return an empty dict
        # or a wrapped dict if strictly needed.
        # Assuming int means "empty/no metrics"
        return {}

    def reset_metrics(self):
        """Reset metrics tracker."""
        self.metrics_tracker.reset()

    def state_dict(self) -> dict[str, Any]:
        """
        Get algorithm state dictionary for checkpointing.
        """
        state = {
            "policy_model": self.policy_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": {
                "learning_rate": self.learning_rate,
                "kl_coeff": self.kl_coeff,
                "gamma": self.gamma,
                "lambda_": self.lambda_,
                "normalize_rewards": self.normalize_rewards,
                "normalize_advantages": self.normalize_advantages,
                "clip_grad_norm": self.clip_grad_norm,
                **self.config,
            },
        }

        if self.ref_model is not None:
            state["ref_model"] = self.ref_model.state_dict()

        return state

    def load_state_dict(self, state: dict[str, Any], strict: bool = True):
        """
        Load algorithm state from checkpoint.
        """
        self.policy_model.load_state_dict(state["policy_model"], strict=strict)
        self.optimizer.load_state_dict(state["optimizer"])

        if "ref_model" in state and self.ref_model is not None:
            self.ref_model.load_state_dict(state["ref_model"], strict=strict)

        # Load config
        if "config" in state:
            config = state["config"]
            self.learning_rate = config.get("learning_rate", self.learning_rate)
            self.kl_coeff = config.get("kl_coeff", self.kl_coeff)
            self.gamma = config.get("gamma", self.gamma)
            self.lambda_ = config.get("lambda_", self.lambda_)
            self.normalize_rewards = config.get("normalize_rewards", self.normalize_rewards)
            self.normalize_advantages = config.get("normalize_advantages", self.normalize_advantages)
            self.clip_grad_norm = config.get("clip_grad_norm", self.clip_grad_norm)

        logger.info("Loaded algorithm state from checkpoint")

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"lr={self.learning_rate}, "
            f"kl_coeff={self.kl_coeff}, "
            f"gamma={self.gamma}, "
            f"lambda={self.lambda_}, "
            f"distributed={self.is_distributed}, "
            f"vllm={self.use_vllm})"
        )


# Public API
__all__ = ["BaseRLHFAlgorithm"]
