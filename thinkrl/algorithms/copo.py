"""
ThinkRL COPO Algorithm
======================

Count-based Online Preference Optimization (COPO) implementation.
Reference: "Online Preference Alignment for Language Models via Count-based Exploration" (ICLR 2025)

COPO extends Online DPO by adding a count-based exploration bonus derived from
a Coin Flipping Network (CFN). The CFN learns to predict the average of random
vectors assigned to each visitation. The magnitude of its output approximates
1/sqrt(N), serving as an exploration bonus to encourage visiting low-count states.

Author: EllanorAI
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass
import random
from typing import Any, Literal

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Dataset

from thinkrl.algorithms.base import BaseRLHFAlgorithm
from thinkrl.models.loss import COPOLoss
from thinkrl.utils.logging import get_logger


logger = get_logger(__name__)


@dataclass
class COPOConfig:
    """Configuration for COPO algorithm."""

    # Learning rate for Policy
    learning_rate: float = 5e-7

    # COPO Exploration parameters
    # Alpha controls the strength of the exploration bonus (see Table 3 in paper)
    alpha: float = 0.1

    # CFN Parameters (Table 4 in paper)
    cfn_learning_rate: float = 1e-4
    cfn_hidden_dim: int = 32
    cfn_output_dim: int = 20
    # Buffer size is critical for online RL to maintain visitation statistics
    cfn_buffer_size: int = 20000

    # DPO parameters
    beta: float = 0.1
    loss_type: Literal["sigmoid", "hinge", "ipo"] = "sigmoid"
    label_smoothing: float = 0.0

    # Online generation
    num_generations_per_prompt: int = 4
    # Paper uses low temp for eval, but exploration requires sampling.
    generation_temperature: float = 1.0
    generation_top_p: float = 1.0
    max_new_tokens: int = 512

    # Training
    n_epochs: int = 1
    batch_size: int = 8
    cfn_batch_size: int = 32
    cfn_epochs: int = 2
    gradient_accumulation_steps: int = 1
    clip_grad_norm: float = 1.0

    # Reference model update
    update_reference_every: int = 1

    # Model Architecture (for CFN input size inference)
    # This should match the hidden size of the policy model (e.g. 4096 for Llama-3-8B)
    hidden_size: int = 4096


class CoinFlippingNetwork(nn.Module):
    """
    Coin Flipping Network (CFN) for pseudo-count estimation.

    Architecture based on paper Section 5.2 / Table 4:
    Input (LLM Hidden) -> Linear(32) -> LeakyReLU -> Linear(20)
    """

    def __init__(self, input_dim: int, hidden_dim: int = 32, output_dim: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.to(dtype=next(self.net.parameters()).dtype))


class ReplayBuffer:
    """
    Replay Buffer to store features of visited states.
    Critically, this allows the CFN to "remember" past visitations.
    As we sample the same state more times, the CFN target average converges to 0.
    """

    def __init__(self, capacity: int, output_dim: int = 20):
        self.output_dim = output_dim
        self.buffer = deque(maxlen=capacity)

    def push(self, features: torch.Tensor):
        """Add batch of features to buffer."""
        # Store on CPU to save VRAM
        for i in range(features.size(0)):
            target = torch.randint(2, (self.output_dim,)).float().mul_(2).sub_(1)
            self.buffer.append((features[i].detach().float().cpu(), target))

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a batch of features."""
        if len(self.buffer) < batch_size:
            items = list(self.buffer)
        else:
            items = random.sample(self.buffer, batch_size)
        features, targets = zip(*items)
        return torch.stack(features), torch.stack(targets)

    def __len__(self):
        return len(self.buffer)


class PreferenceDataset(Dataset):
    """Dataset for preference pairs."""

    def __init__(self, data: list[dict[str, Any]]):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class COPOAlgorithm(BaseRLHFAlgorithm):
    """
    Count-based Online Preference Optimization (COPO).

    Paper Logic:
    - Objective: maximize J = J_DPO + alpha * E[1/sqrt(N)]
    - 1/sqrt(N) is approximated by ||CFN(s)|| / sqrt(d)
    - CFN is trained to regress to random Rademacher vectors {-1, 1}^d.
    - If a state is visited N times, CFN learns the average of N random vectors.
    - The magnitude of the average of N random vectors scales as 1/sqrt(N).
    """

    def __init__(
        self,
        policy_model: nn.Module,
        reference_model: nn.Module | None = None,
        reward_model: nn.Module | None = None,
        config: COPOConfig | None = None,
        optimizer: Optimizer | None = None,
        tokenizer: Any | None = None,
        **kwargs,
    ):
        config = config or COPOConfig()

        super().__init__(
            policy_model=policy_model,
            ref_model=reference_model,
            optimizer=optimizer,
            learning_rate=config.learning_rate,
            kl_coeff=config.beta,
            clip_grad_norm=config.clip_grad_norm,
            tokenizer=tokenizer,
            **kwargs,
        )

        # After super(), not before: BaseRLHFAlgorithm.__init__ ends with
        # `self.config = kwargs`, so assigning here first left self.config as a dict and
        # the `self.config.hidden_size` below raised AttributeError. COPOAlgorithm could
        # not be constructed at all, which went unnoticed because the module was
        # unreachable until #90 exported it and had no tests until #132.
        self.config: COPOConfig = config
        if config.update_reference_every < 1:
            raise ValueError("update_reference_every must be positive")

        # Tokenizer is mandatory for COPO (RM encoding, pairing)
        if self.tokenizer is None:
            raise ValueError("COPO requires a tokenizer to be passed to the constructor.")

        self.reward_model = reward_model
        if self.reward_model is None:
            raise ValueError("COPO requires a reward model to score generations.")

        # Ensure ref_model exists
        if self.ref_model is None:
            logger.info("No reference model provided. Creating a copy of the policy model.")
            self.ref_model = copy.deepcopy(self.policy_model)

        # Freeze reference model and reward model
        self.ref_model.eval()
        self.ref_model.requires_grad_(False)
        self.reward_model.eval()
        self.reward_model.requires_grad_(False)

        # Initialize CFN
        self.cfn = CoinFlippingNetwork(
            input_dim=self.config.hidden_size,
            hidden_dim=self.config.cfn_hidden_dim,
            output_dim=self.config.cfn_output_dim,
        ).to(next(self.policy_model.parameters()).device)

        self.cfn_optimizer = torch.optim.AdamW(self.cfn.parameters(), lr=self.config.cfn_learning_rate)

        # CFN Replay Buffer
        self.cfn_buffer = ReplayBuffer(self.config.cfn_buffer_size, self.config.cfn_output_dim)
        self.original_pairs: dict[str, tuple[str, str]] = {}
        # Reuse a frozen matching reward backbone to avoid another model on the GPU.
        encoder = getattr(self.reward_model, "model", None)
        if getattr(getattr(encoder, "config", None), "hidden_size", None) != config.hidden_size:
            encoder = copy.deepcopy(self.ref_model)
        self.feature_encoder = encoder.eval().requires_grad_(False)

        # Initialize Loss Function
        self.loss_fn = COPOLoss(
            beta=self.config.beta,
            alpha=self.config.alpha,
            cfn_output_dim=self.config.cfn_output_dim,
            loss_type=self.config.loss_type,
        )

        self.iteration_count = 0
        self.accumulated_loss = 0.0
        self.steps_since_update = 0

    def generate_responses(self, prompts: list[str]) -> list[list[str]]:
        """Generate multiple responses per prompt to find best/worst pairs."""
        n_samples = self.config.num_generations_per_prompt

        # Generation continues from the last column. Restore right padding for scoring.
        assert self.tokenizer is not None
        side = getattr(self.tokenizer, "padding_side", "right")
        try:
            self.tokenizer.padding_side = "left"
            outputs = self.generate_rollouts(
                prompts,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.generation_temperature,
                top_p=self.config.generation_top_p,
                top_k=-1 if self.use_vllm else 0,
                repetition_penalty=1.0,
                num_return_sequences=n_samples,
                do_sample=True,  # Critical for exploration
                return_logprobs=False,
                **(
                    {}
                    if self.use_vllm
                    else {
                        "generation_model": self.ref_model,
                        "keep_eos": True,
                        "eos_token_id": self.tokenizer.eos_token_id,
                    }
                ),
            )
        finally:
            self.tokenizer.padding_side = side

        flat_texts = outputs["text"]

        # Reshape [P * N] -> [P, N]
        grouped_responses = []
        for i in range(0, len(flat_texts), n_samples):
            grouped_responses.append(flat_texts[i : i + n_samples])

        return grouped_responses

    def score_responses(self, prompts: list[str], responses: list[list[str]]) -> list[list[float]]:
        """Score generated responses using the reward model."""
        all_scores = []
        flat_inputs = []

        # Pylance fix: tokenizer is asserted not None in __init__
        tokenizer = self.tokenizer
        reward_model = self.reward_model
        assert tokenizer is not None
        assert reward_model is not None

        # Match the EOS pooling position used during reward model training.
        for prompt, res_list in zip(prompts, responses):
            for res in res_list:
                text = f"{prompt}{res}"
                eos = getattr(tokenizer, "eos_token", None)
                if eos and not text.endswith(eos):
                    text += eos
                flat_inputs.append(text)

        batch_size = self.config.batch_size
        device = next(reward_model.parameters()).device

        with torch.no_grad():
            for i in range(0, len(flat_inputs), batch_size):
                batch_texts = flat_inputs[i : i + batch_size]
                inputs = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.config.max_new_tokens + 512,
                ).to(device)

                # Robust RM call
                try:
                    scores = reward_model(**inputs)
                except TypeError:
                    # Specific exception for unexpected kwargs
                    scores = reward_model(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                    )
                except Exception as e:
                    logger.warning(f"Reward model inference failed with: {e}. Attempting fallback.")
                    scores = reward_model(inputs["input_ids"])

                # Handle various output formats (Logits, Tuples, etc.)
                if hasattr(scores, "logits"):
                    scores = scores.logits
                elif isinstance(scores, tuple):
                    scores = scores[0]

                # Squeeze to ensure 1D tensor
                if isinstance(scores, torch.Tensor):
                    if scores.dim() > 1:
                        scores = scores.squeeze(-1)
                    scores = scores.float().cpu().tolist()
                elif isinstance(scores, list):
                    pass
                else:
                    # Scalar fallback
                    scores = [float(scores)] * len(batch_texts)

                all_scores.extend(scores)

        # Regroup scores
        grouped_scores = []
        offset = 0
        for group in responses:
            grouped_scores.append(all_scores[offset : offset + len(group)])
            offset += len(group)

        return grouped_scores

    def create_preference_pairs(
        self,
        prompts: list[str],
        responses: list[list[str]],
        rewards: list[list[float]],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """
        Create DPO pairs and collect ALL generated text for CFN.
        Returns: (Preference Pairs, All Visited Texts)
        """
        preference_data = []
        all_visited_texts = []

        for prompt, res_list, score_list in zip(prompts, responses, rewards):
            # 1. Collect all visited states for CFN
            generated = res_list[: self.config.num_generations_per_prompt]
            for res in generated:
                all_visited_texts.append(f"{prompt}{res}")

            if len(res_list) < 2:
                continue

            # 2. Create Pairs (Best vs Worst)
            paired = list(zip(res_list, score_list))
            best_res, best_score = max(paired, key=lambda x: x[1])
            worst_res, worst_score = min(paired, key=lambda x: x[1])

            # Only train if there is a margin
            if best_score > worst_score:
                preference_data.append(
                    {
                        "prompt": prompt,
                        "chosen": f"{prompt}{best_res}",
                        "rejected": f"{prompt}{worst_res}",
                        # One unranked reference draw per prompt (COPO Eq. 16).
                        "sample": f"{prompt}{generated[0]}",
                        "margin": best_score - worst_score,
                    }
                )

        return preference_data, all_visited_texts

    def extract_features(self, batch_texts: list[str]) -> torch.Tensor:
        """
        Extract features (phi(x,y)) for CFN.
        Use a fixed encoder across all visits and reference updates.
        """
        assert self.tokenizer is not None

        device = next(self.policy_model.parameters()).device
        inputs = self.tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True).to(device)

        return self._features(inputs.input_ids, inputs.attention_mask)

    @torch.no_grad()
    def _features(self, input_ids, attention_mask):
        outputs = self.feature_encoder(
            input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, return_dict=True
        )
        last_hidden = outputs.hidden_states[-1]
        # Pool EOS token
        seq_lengths = attention_mask.size(1) - 1 - attention_mask.long().flip(1).argmax(1)
        seq_lengths = torch.clamp(seq_lengths, min=0, max=last_hidden.size(1) - 1)

        features = last_hidden[torch.arange(last_hidden.size(0)), seq_lengths]

        return features.float()

    def train_cfn(self, all_texts: list[str]):
        """
        Train the Coin Flipping Network.
        """
        logger.info(f"Updating CFN with {len(all_texts)} new samples...")

        # 1. Feature Extraction (in batches)
        batch_size = self.config.cfn_batch_size
        new_features = []
        for i in range(0, len(all_texts), batch_size):
            batch = all_texts[i : i + batch_size]
            feats = self.extract_features(batch)
            new_features.append(feats)

        if new_features:
            # Push new features to replay buffer
            self.cfn_buffer.push(torch.cat(new_features, dim=0))

        if len(self.cfn_buffer) < self.config.cfn_batch_size:
            return

        # 2. Training Loop
        self.cfn.train()
        device = next(self.cfn.parameters()).device
        loss_fn = nn.MSELoss()  #

        # Calculate iterations based on buffer size and epochs
        n_batches_per_epoch = max(1, len(self.cfn_buffer) // self.config.cfn_batch_size)
        n_updates = n_batches_per_epoch * self.config.cfn_epochs
        # Optional: Cap max updates if buffer gets huge
        n_updates = min(n_updates, 200)

        total_loss = 0.0
        for _ in range(n_updates):
            # Sample from buffer
            batch_feats, targets = self.cfn_buffer.sample(self.config.cfn_batch_size)
            batch_feats, targets = batch_feats.to(device), targets.to(device)

            self.cfn_optimizer.zero_grad()
            preds = self.cfn(batch_feats)
            loss = loss_fn(preds, targets)
            loss.backward()
            self.cfn_optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / n_updates if n_updates > 0 else 0.0
        logger.info(f"CFN Updated ({n_updates} steps). Avg Loss: {avg_loss:.4f}")

    def prepare_batch(self, batch_data: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """Tokenize batch for DPO."""
        assert self.tokenizer is not None

        chosen_texts = [x["chosen"] for x in batch_data]
        rejected_texts = [x["rejected"] for x in batch_data]

        device = next(self.policy_model.parameters()).device

        samples = [x.get("sample", x["chosen"]) for x in batch_data]
        enc = self.tokenizer(
            chosen_texts + rejected_texts + samples, return_tensors="pt", padding=True, truncation=True
        ).to(device)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        labels = ids.masked_fill(mask == 0, -100)
        prompts = [row.get("prompt", "") for row in batch_data]
        if any(prompts):
            prompt_ids = self.tokenizer(prompts, add_special_tokens=False)["input_ids"]
            lengths = torch.tensor([len(tokens) for tokens in prompt_ids], device=device).repeat(3)
            if self.tokenizer.bos_token_id is not None:
                first = ids.gather(1, mask.long().argmax(1, keepdim=True)).squeeze(1)
                lengths += (first == self.tokenizer.bos_token_id).long()
            labels.masked_fill_(mask.cumsum(1) <= lengths[:, None], -100)

        result = {}
        for key, tensor in (("input_ids", ids), ("attention_mask", mask), ("labels", labels)):
            result[f"chosen_{key}"], result[f"rejected_{key}"], result[f"sample_{key}"] = tensor.chunk(3)
        return result

    def compute_loss(self, batch: dict[str, Any]) -> dict[str, Any]:
        """
        Compute COPO Loss = DPO Loss + Exploration Bonus.
        """
        batch_size = batch["chosen_input_ids"].size(0)
        keys = ["chosen", "rejected"]
        if "sample_input_ids" in batch:
            keys.append("sample")

        def combine(field):
            return torch.cat([batch[f"{key}_{field}"] for key in keys])

        ids, mask, labels = combine("input_ids"), combine("attention_mask"), combine("labels")
        split = 2 * batch_size
        # Direct preference-only callers have no unranked draw and use DPO alone.
        features = self._features(ids[split:], mask[split:]) if len(keys) == 3 else None

        def sequence_scores(model):
            output = model(input_ids=ids, attention_mask=mask)
            logits = output.logits if hasattr(output, "logits") else output[0] if isinstance(output, tuple) else output
            return self.get_log_probs(logits, labels).float().sum(-1)

        with torch.no_grad():
            reference = sequence_scores(self.ref_model)
        policy = sequence_scores(self.policy_model)
        total_loss, metrics = self.loss_fn(
            policy_log_probs=policy[:split],
            ref_log_probs=reference[:split],
            sample_features=features,
            cfn_model=self.cfn,
            batch_size=batch_size,
            sample_log_ratio=policy[split:] - reference[split:],
        )

        # COPOLoss detaches every entry in `metrics`, including "loss", because they are
        # for reporting. Returning that dict unchanged meant training_step called
        # .backward() on a tensor with no graph, so COPO could not train. The live tensor
        # goes under "loss" and the detached copy keeps its own key, matching star.py.
        return {**metrics, "loss": total_loss, "loss_val": metrics["loss"]}

    def training_step(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Training step with Gradient Accumulation."""
        self.policy_model.train()

        # Forward & Backward
        loss_dict = self.compute_loss(batch)
        loss = loss_dict["loss"]

        # Scale for accumulation
        loss = loss / self.config.gradient_accumulation_steps
        loss.backward()

        self.accumulated_loss += loss.item()
        self.steps_since_update += 1

        grad_norm = 0.0

        # Update weights if accumulation steps reached
        if self.steps_since_update >= self.config.gradient_accumulation_steps:
            if self.config.clip_grad_norm > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), self.config.clip_grad_norm)

            self.optimizer.step()
            self.optimizer.zero_grad()
            self.steps_since_update = 0
            self.accumulated_loss = 0.0

        metrics = {k: float(v.item()) if isinstance(v, torch.Tensor) else float(v) for k, v in loss_dict.items()}
        metrics["grad_norm"] = float(grad_norm)
        return metrics

    def run_iteration(self, prompts: list[str]) -> dict[str, Any]:
        """Execute one COPO iteration."""
        self.iteration_count += 1
        logger.info(f"Starting COPO Iteration {self.iteration_count}")

        # 1. Generate
        logger.info(f"Generating responses for {len(prompts)} prompts...")
        responses = self.generate_responses(prompts)

        # 2. Score
        logger.info("Scoring responses...")
        responses = [group + list(self.original_pairs.get(prompt, ())) for prompt, group in zip(prompts, responses)]
        rewards = self.score_responses(prompts, responses)

        # 3. Create Pairs & Collect VISITED states
        raw_data, all_visited_texts = self.create_preference_pairs(prompts, responses, rewards)

        self.train_cfn(all_visited_texts)
        if not raw_data:
            logger.warning("No preference pairs created (insufficient margin/samples).")
            return {}

        # 5. Train Policy
        dataset = PreferenceDataset(raw_data)
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=self.prepare_batch,
        )

        logger.info(f"Training Policy on {len(dataset)} pairs...")
        for _ in range(self.config.n_epochs):
            for batch in dataloader:
                metrics = self.training_step(batch)
                # FIX: use update_dict instead of update
                self.metrics_tracker.update_dict(metrics)

        # Gradient Accumulation Cleanup
        if self.steps_since_update > 0:
            if self.config.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), self.config.clip_grad_norm)
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.steps_since_update = 0

        # 6. Update Reference
        if self.iteration_count % self.config.update_reference_every == 0:
            logger.info("Updating Reference Model...")
            self.ref_model.load_state_dict(self.policy_model.state_dict())

        return self.get_metrics()

    def state_dict(self) -> dict[str, Any]:
        """Save algorithm state including CFN and Buffer."""
        # Use base class implementation for common components
        state = super().state_dict()

        # Add COPO-specific state
        state.update(
            {
                "iteration_count": self.iteration_count,
                "cfn": self.cfn.state_dict(),
                "cfn_optimizer": self.cfn_optimizer.state_dict(),
                "cfn_buffer": list(self.cfn_buffer.buffer),
            }
        )
        return state

    def load_state_dict(self, state: dict[str, Any], strict: bool = True):
        """Load algorithm state."""
        # Use base class implementation
        super().load_state_dict(state, strict=strict)

        # Load COPO-specific state
        self.iteration_count = state.get("iteration_count", 0)

        if "cfn" in state:
            self.cfn.load_state_dict(state["cfn"])
        if "cfn_optimizer" in state:
            self.cfn_optimizer.load_state_dict(state["cfn_optimizer"])
        if "cfn_buffer" in state:
            self.cfn_buffer.buffer.clear()
            for visit in state["cfn_buffer"]:
                if isinstance(visit, torch.Tensor):  # Pre-target checkpoints
                    self.cfn_buffer.push(visit.unsqueeze(0))
                else:
                    self.cfn_buffer.buffer.append(visit)


def create_copo(
    policy_model,
    reference_model=None,
    reward_model=None,
    config: COPOConfig | None = None,
    **kwargs,
) -> COPOAlgorithm:
    """Factory function to create COPO algorithm."""
    return COPOAlgorithm(policy_model, reference_model, reward_model, config, **kwargs)


__all__ = ["COPOConfig", "COPOAlgorithm", "create_copo"]
