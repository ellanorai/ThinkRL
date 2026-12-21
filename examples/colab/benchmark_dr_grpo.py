"""Train Dr.GRPO using sampled continuations and HellaSwag training endings."""

from collections import Counter
from dataclasses import asdict
import re

import torch
from transformers import GenerationConfig

from thinkrl.algorithms.dr_grpo import DrGRPOConfig
from thinkrl.training.dr_grpo_trainer import DrGRPOTrainer


def word_f1(text, target):
    """Score repeated words only up to their frequency in the target."""
    a, b = (Counter(re.findall(r"\w+", s.casefold())) for s in (text, target))
    return 2 * sum((a & b).values()) / max(1, sum(a.values()) + sum(b.values()))


def train_dr_grpo(policy, tokenizer, pairs, device):
    data = []
    for pair in pairs:
        boundary = pair["prompt_length"]
        tokens = pair["chosen_input_ids"]
        ids = torch.tensor(tokens[:boundary])
        data.append(
            {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "prompt_text": tokenizer.decode(ids),
                "target": tokenizer.decode(tokens[boundary:]),
            }
        )

    active_groups = 0

    def reward(prompts, completions, targets):
        nonlocal active_groups
        scores = torch.tensor([word_f1(c, t) for c, t in zip(completions, targets, strict=True)])
        active_groups += int(scores.max() > scores.min())
        return scores

    config = DrGRPOConfig(group_size=4, learning_rate=1e-6, kl_coeff=0.0, entropy_coeff=0.0)
    generation = GenerationConfig(
        max_new_tokens=16,
        do_sample=True,
        top_k=0,
        top_p=1.0,
        temperature=1.0,
        num_return_sequences=config.group_size,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    # Disable weight decay so a zero reward gradient cannot pass the update check.
    optimizer = torch.optim.AdamW(policy.parameters(), lr=config.learning_rate, weight_decay=0, foreach=False)
    policy.config.use_cache = True
    trainer = DrGRPOTrainer(
        model=policy,
        config=config,
        optimizer=optimizer,
        tokenizer=tokenizer,
        dataset=data,
        reward_fn=reward,
        generation_config=generation,
        device=device,
    )
    metrics = trainer.train(steps=len(data), batch_size=1)
    if not active_groups:
        raise RuntimeError("All Dr.GRPO rewards were tied. Increase the number of training prompts.")
    policy.config.use_cache = False
    return {
        **asdict(config),
        "reward": "word_f1",
        "groups_with_reward_variation": active_groups,
        "max_new_tokens": generation.max_new_tokens,
        "last_loss": metrics["loss"],
        "steps": len(data),
    }
