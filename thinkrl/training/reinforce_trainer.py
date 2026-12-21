"""On-policy REINFORCE training with local autoregressive rollouts."""

from transformers import GenerationConfig

from thinkrl.algorithms.reinforce import REINFORCEAlgorithm, REINFORCEConfig
from thinkrl.training.grpo_trainer import GRPOTrainer


class REINFORCETrainer(GRPOTrainer):
    """Apply the Monte Carlo policy gradient once per rollout."""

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
        config = config or REINFORCEConfig()
        if not callable(reward_fn):
            raise ValueError("REINFORCE needs a reward function")
        generation_config = generation_config or GenerationConfig(
            max_new_tokens=128,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            num_return_sequences=1,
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
        if config.kl_coeff and ref_model is None:
            raise ValueError("A positive KL coefficient requires a frozen reference")
        algorithm = REINFORCEAlgorithm(model, config=config, ref_model=ref_model, optimizer=optimizer)
        super().__init__(
            algorithm=algorithm,
            tokenizer=tokenizer,
            dataset=dataset,
            reward_fn=reward_fn,
            generation_config=generation_config,
            **kwargs,
        )
