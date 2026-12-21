"""On-policy RLOO training with local autoregressive rollouts."""

from transformers import GenerationConfig

from thinkrl.algorithms.rloo import RLOOAlgorithm, RLOOConfig
from thinkrl.training.grpo_trainer import GRPOTrainer


class RLOOTrainer(GRPOTrainer):
    """Sample independent answers in complete leave-one-out groups."""

    def __init__(
        self,
        model,
        tokenizer,
        dataset,
        reward_fn,
        config=None,
        ref_model=None,
        optimizer=None,
        generation_config=None,
        **kwargs,
    ):
        config = config or RLOOConfig()
        if not callable(reward_fn):
            raise ValueError("RLOO needs a reward function")
        generation_config = generation_config or GenerationConfig(
            max_new_tokens=128,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            num_return_sequences=config.num_samples,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        if (
            not generation_config.do_sample
            or generation_config.temperature != 1.0
            or generation_config.top_p != 1.0
            or generation_config.top_k != 0
        ):
            raise ValueError("Use independent policy samples with temperature=1, top_p=1 and top_k=0")
        if generation_config.num_return_sequences != config.num_samples:
            raise ValueError("num_return_sequences must equal RLOO num_samples")
        algorithm = RLOOAlgorithm(model, config=config, ref_model=ref_model, optimizer=optimizer)
        super().__init__(
            algorithm=algorithm,
            tokenizer=tokenizer,
            dataset=dataset,
            reward_fn=reward_fn,
            generation_config=generation_config,
            **kwargs,
        )

    def train(self, steps=1000, batch_size=None, **kwargs):
        metrics = super().train(steps=steps, batch_size=batch_size or self.config.batch_size, **kwargs)
        if self.algorithm.update.pending:
            metrics["grad_norm"] = self.algorithm.update.flush()
        return metrics
