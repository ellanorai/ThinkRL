from collections.abc import Callable
import copy
from typing import Any, Union

import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import GenerationConfig, PreTrainedTokenizer

from thinkrl.algorithms.star import STaRAlgorithm, STaRConfig
from thinkrl.data.datasets import RLHFDataset
from thinkrl.data.loaders import RLHFDataLoader
from thinkrl.evaluation.periodic import build_periodic_evaluator
from thinkrl.models.actor import Actor
from thinkrl.training.rollout_masks import local_rollout
from thinkrl.utils.checkpoint import CheckpointManager, save_training_checkpoint
from thinkrl.utils.logging import get_logger


logger = get_logger(__name__)


class STaRTrainer:
    """
    Trainer for STaR (Self-Taught Reasoner).

    Orchestrates the iterative loop:
    1. Sample prompts & generate rationales (Bootstrapping).
    2. Identify correct answers and buffer successful rationales.
    3. For failed samples, provide "hints" and rationalise (Rationalization).
    4. Reset model to base weights.
    5. Fine-tune on the collected dataset.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: PreTrainedTokenizer,
        dataset: RLHFDataset,
        reward_fn: Callable[[list[str], list[str]], torch.Tensor],
        config: STaRConfig | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        generation_config: GenerationConfig | None = None,
        device: Union[str, torch.device] | None = None,
        **algo_kwargs,
    ):
        self.tokenizer = tokenizer
        self.dataset = dataset
        self.reward_fn = reward_fn
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Save base model weights for the "Reset-to-Base" protocol
        self.base_model_state = copy.deepcopy(model.state_dict())
        self.model = model

        self.config = config or STaRConfig()

        self.generation_config = generation_config or GenerationConfig(
            max_new_tokens=256,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        self.algorithm = STaRAlgorithm(policy_model=model, optimizer=optimizer, config=self.config, **algo_kwargs)
        self.algorithm.to(self.device)

    def train(
        self,
        iterations: int | None = None,
        checkpoint_dir: str | None = None,
        save_every: int = 1,
        max_checkpoints: int = 5,
        eval_dataset: Any = None,
        eval_every: int = 0,
        eval_batch_size: int = 8,
        eval_max_new_tokens: int = 128,
    ):
        """
        Main STaR loop.

        Args:
            iterations: Number of STaR iterations; defaults to config.max_iterations.
            checkpoint_dir: Where to write checkpoints. Nothing is written without it.
            save_every: Save every N iterations; 0 disables periodic saves. A final
                checkpoint is still written whenever checkpoint_dir is set.
            max_checkpoints: How many checkpoints to keep before the oldest rotates out.
            eval_dataset: Optional held-out set, evaluated with the same reward function.
                STaR retrains from base weights each iteration, so the training reward says
                nothing about whether iteration N is better than N-1; a held-out number is
                the only thing that does.
            eval_every: Evaluate every N iterations. 0 disables evaluation.
            eval_batch_size: Prompts per generation batch during evaluation.
            eval_max_new_tokens: Generation budget per prompt during evaluation.
        """
        iterations = iterations or self.config.max_iterations
        evaluator = build_periodic_evaluator(
            model=self.model,
            tokenizer=self.tokenizer,
            reward_fn=self.reward_fn,
            dataset=eval_dataset,
            every=eval_every,
            batch_size=eval_batch_size,
            max_new_tokens=eval_max_new_tokens,
        )
        checkpointer = (
            CheckpointManager(
                checkpoint_dir,
                max_checkpoints=max_checkpoints,
                # With a held-out signal available, "best" means best on it rather than
                # last written. Without one there is nothing honest to rank by.
                metric_name="eval/reward_mean" if evaluator.enabled else None,
                mode="max",
            )
            if checkpoint_dir
            else None
        )

        logger.info(f"Starting STaR training for {iterations} iterations...")

        for iter_idx in range(iterations):
            logger.info(f"Iteration {iter_idx + 1}/{iterations}")

            # 1 & 2. Bootstrapping & Filtering
            collected_data = self.collect_successful_rationales(iter_idx)

            if not collected_data:
                logger.warning("No successful rationales found in this iteration. Skipping training step.")
                continue

            # 4. Reset Model to Base weights
            logger.info("Resetting model to base pre-trained weights...")
            self.model.load_state_dict(self.base_model_state)
            self.algorithm.optimizer.state.clear()

            # 5. Fine-tune on collected data
            self.fine_tune(collected_data, iter_idx)

            # Evaluate before saving, so a checkpoint written on this iteration carries
            # the held-out metric the manager ranks "best" by.
            eval_metrics = evaluator.maybe_evaluate(iter_idx + 1)

            if save_every and (iter_idx + 1) % save_every == 0:
                save_training_checkpoint(
                    checkpointer,
                    model=self.model,
                    epoch=iter_idx,
                    step=iter_idx + 1,
                    metrics=eval_metrics or None,
                )

        # A final pass, so the last checkpoint is ranked on the same footing as the rest
        # rather than being the only one without a held-out number.
        save_training_checkpoint(
            checkpointer,
            model=self.model,
            epoch=iterations - 1,
            step=iterations,
            metrics=evaluator.evaluate() or None,
        )

    def collect_successful_rationales(self, iter_idx: int):
        """
        Generates rationales and filters them based on correctness.
        Also performs the Rationalization step for failed samples.
        """
        dataloader = RLHFDataLoader(
            dataset=self.dataset,
            tokenizer=self.tokenizer,
            batch_size=self.config.generation_batch_size,
            shuffle=True,
            drop_last=False,
        )

        successful_samples = []

        for batch in tqdm(dataloader, desc="STaR collection"):
            prompts = batch["prompt_text"]
            targets = batch.get("target", None)

            # Step 1: Bootstrapping (Generation)
            rollout = self.generate_and_filter(prompts, targets)
            successful_samples.extend(rollout["success_data"])

            # Step 3: Rationalization (Hint-based)
            if rollout["failed_prompts"]:
                rationalized = self.rationalize(rollout["failed_prompts"], rollout["failed_targets"])
                successful_samples.extend(rationalized)

        logger.info(f"Iteration {iter_idx}: Collected {len(successful_samples)} successful reasoning chains.")
        return successful_samples

    @torch.no_grad()
    def _generate(self, prompts):
        self.model.eval()
        side = self.tokenizer.padding_side
        try:
            self.tokenizer.padding_side = "left"
            inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        finally:
            self.tokenizer.padding_side = side
        # Actor.generate supplies its own defaults, overriding the requested generation budget.
        model = self.model.model if isinstance(self.model, Actor) else self.model
        outputs = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            generation_config=self.generation_config,
            # Explicit arguments take precedence over model-specific sampling defaults.
            repetition_penalty=self.generation_config.repetition_penalty,
            temperature=self.generation_config.temperature,
            top_p=self.generation_config.top_p,
            top_k=self.generation_config.top_k,
        )
        rollout = local_rollout(outputs, inputs.attention_mask, 1, self.tokenizer.eos_token_id)
        completions = self.tokenizer.batch_decode(rollout["generated_ids"], skip_special_tokens=True)
        return inputs, [row[row != -100] for row in rollout["labels"]], completions

    def generate_and_filter(self, prompts: list[str], targets: list[str] = None):
        """
        Standard generation and correctness filtering.
        """
        inputs, generated, completions = self._generate(prompts)

        # Identity correct ones
        rewards = self.reward_fn(prompts, completions, targets=targets)

        success_data = []
        failed_prompts = []
        failed_targets = []

        for i, r in enumerate(rewards):
            if r > 0.5:  # Correct
                # Store (input_ids, labels) where labels mask the prompt
                prompt_ids = inputs.input_ids[i][inputs.attention_mask[i] == 1]
                gen_ids = generated[i]
                full_seq = torch.cat([prompt_ids, gen_ids])
                labels = full_seq.clone()
                labels[: len(prompt_ids)] = -100
                success_data.append({"input_ids": full_seq, "labels": labels})
            else:
                failed_prompts.append(prompts[i])
                if targets:
                    failed_targets.append(targets[i])

        return {"success_data": success_data, "failed_prompts": failed_prompts, "failed_targets": failed_targets}

    def rationalize(self, failed_prompts: list[str], failed_targets: list[str]):
        """
        Backward reasoning: provide the correct answer as a hint.
        """
        if not failed_targets:
            return []

        hint_prompts = [
            p + "\n" + self.config.rationalization_hint_format.format(answer=t)
            for p, t in zip(failed_prompts, failed_targets)
        ]

        inputs, generated, completions = self._generate(hint_prompts)

        # Verify if the rationalized chain still leads to the correct answer
        # (Though we provided the answer, we want a valid logical chain)
        rewards = self.reward_fn(hint_prompts, completions, targets=failed_targets)

        # The hint is for generation only. Train against the original question.
        originals = self.tokenizer(failed_prompts, return_tensors="pt", padding=True).to(self.device)
        rationalized_data = []
        for i, r in enumerate(rewards):
            if r > 0.5:
                prompt_ids = originals.input_ids[i][originals.attention_mask[i] == 1]
                gen_ids = generated[i]
                full_seq = torch.cat([prompt_ids, gen_ids])
                labels = full_seq.clone()
                labels[: len(prompt_ids)] = -100
                rationalized_data.append({"input_ids": full_seq, "labels": labels})

        return rationalized_data

    def fine_tune(self, collected_data: list[dict], iter_idx: int):
        """
        Standard SFT on the collected dataset.
        Applies scaling: 40 * 1.2^iter
        """
        # Calculate steps
        steps = int(self.config.base_training_steps * (self.config.step_scaling_factor**iter_idx))
        logger.info(f"Iteration {iter_idx}: Fine-tuning for {steps} steps.")

        # Create a simple loader for the collected tokens
        # For simplicity in this implementation, we manually loop over the collected data
        # or use a Small Batch DataLoader helper.

        self.model.train()

        bs = self.config.train_batch_size
        groups = self.algorithm.optimizer.param_groups
        base_rates = [group["lr"] for group in groups]
        for step in tqdm(range(steps), desc="STaR training"):
            # Permutation-based sampling: cycle through data, reshuffle each epoch
            if step % len(collected_data) == 0:
                perm = torch.randperm(len(collected_data))
            offset = (step * bs) % len(collected_data)
            indices = [perm[i % len(perm)].item() for i in range(offset, offset + bs)]
            batch = []
            max_len = 0
            for idx in indices:
                item = collected_data[idx]
                batch.append(item)
                max_len = max(max_len, len(item["input_ids"]))

            # Pad batch
            input_ids = torch.full((len(batch), max_len), self.tokenizer.pad_token_id, dtype=torch.long)
            labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
            attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long)

            for i, item in enumerate(batch):
                seq_len = len(item["input_ids"])
                input_ids[i, :seq_len] = item["input_ids"]
                labels[i, :seq_len] = item["labels"]
                attn_mask[i, :seq_len] = 1

            batch_tensor = {
                "input_ids": input_ids.to(self.device),
                "labels": labels.to(self.device),
                "attention_mask": attn_mask.to(self.device),
            }

            scale = min(1.0, (step + 1) / max(1, self.config.warmup_steps))
            try:
                for group, rate in zip(groups, base_rates, strict=True):
                    group["lr"] = rate * scale
                metrics = self.algorithm.training_step(batch_tensor)
            finally:
                for group, rate in zip(groups, base_rates, strict=True):
                    group["lr"] = rate

            if step % 10 == 0:
                logger.debug(f"Step {step}/{steps}: Loss={metrics['loss_val']:.4f}")
