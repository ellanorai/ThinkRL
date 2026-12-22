"""Adapt GSM8K train rows to each dedicated ThinkRL trainer."""

import copy
from decimal import Decimal

import torch
from transformers import AutoModel

from thinkrl.algorithms import ALGORITHMS, CONFIGS
from thinkrl.models.critic import Critic
from thinkrl.training.copo_trainer import COPOTrainer, COPOTrainerConfig
from thinkrl.training.dapo_trainer import DAPOTrainer
from thinkrl.training.dpo_trainer import DPOTrainer, DPOTrainerConfig
from thinkrl.training.dr_grpo_trainer import DrGRPOTrainer
from thinkrl.training.grpo_trainer import GRPOTrainer
from thinkrl.training.gspo_trainer import GSPOTrainer
from thinkrl.training.ipo_trainer import IPOTrainer
from thinkrl.training.kto_trainer import KTOTrainer
from thinkrl.training.orpo_trainer import ORPOTrainer
from thinkrl.training.papo_trainer import PAPOTrainer
from thinkrl.training.ppo_trainer import PPOTrainer
from thinkrl.training.prime_trainer import PRIMETrainer
from thinkrl.training.reinforce_pp_trainer import ReinforcePPTrainer
from thinkrl.training.reinforce_trainer import REINFORCETrainer
from thinkrl.training.rloo_trainer import RLOOTrainer
from thinkrl.training.star_trainer import STaRTrainer
from thinkrl.training.vapo_trainer import VAPOTrainer


ONLINE = {
    "rloo": RLOOTrainer,
    "reinforce": REINFORCETrainer,
    "grpo": GRPOTrainer,
    "dr_grpo": DrGRPOTrainer,
    "ppo": PPOTrainer,
    "vapo": VAPOTrainer,
    "dapo": DAPOTrainer,
    "gspo": GSPOTrainer,
    "prime": PRIMETrainer,
    "papo": PAPOTrainer,
    "kto": KTOTrainer,
    "reinforce_pp": ReinforcePPTrainer,
}
PAIRED = {"ipo", "orpo", "dpo", "copo"}
METHODS = sorted(set(ONLINE) | PAIRED | {"star"})


def preference_pairs(dataset, solutions, tok, seed):
    """Keep the reasoning fixed. Perturb only the final number by one."""
    import random

    rng = random.Random(seed)
    pairs = []
    for row, solution in zip(dataset, solutions, strict=True):
        prefix = row["input_ids"].tolist()
        reasoning, marker, _ = solution.rpartition("####")
        if not marker:
            raise ValueError("Missing GSM8K final answer")
        pair = {"prompt_length": len(prefix)}
        correct = Decimal(row["target"])
        wrong = correct + rng.choice([-1, 1])
        for side, value in (("chosen", correct), ("rejected", wrong)):
            ids = prefix + tok.encode(f"{reasoning}#### {value}", add_special_tokens=False) + [tok.eos_token_id]
            pair[side + "_input_ids"] = ids
            pair[side + "_attention_mask"] = [1] * len(ids)
        if pair["chosen_input_ids"] == pair["rejected_input_ids"]:
            raise ValueError("Tokenizer cannot distinguish the two final answers")
        pairs.append(pair)
    return pairs


def gsm8k_scorer(dataset, eos, strict, bonus=0.0):
    """Use only the prompt's training target, with the same grading rule as online training."""
    from benchmark_gsm8k_lora import verified_reward

    targets = {row["prompt_text"]: row["target"] for row in dataset}

    def score(prompt, response):
        answer = response.removesuffix(eos) if eos else response
        return float(verified_reward(answer, targets[prompt], strict, bonus)[0])

    return score


def configure_math(name, config):
    """Task-specific choices for sparse terminal rewards, separate from library defaults."""
    if name == "ppo":
        config.gamma = config.gae_lambda = 1.0
        return dict(gamma=config.gamma, gae_lambda=config.gae_lambda)
    if name == "copo":
        # At policy == reference, the preference gradient magnitude is beta/2.
        config.alpha = config.beta / 4
        config.max_exploration_bonus = 1.0
        return dict(
            ranker="training_target",
            alpha=config.alpha,
            beta=config.beta,
            max_exploration_bonus=config.max_exploration_bonus,
        )
    return {}


def fit(args, model, tok, dataset, solutions, reward_fn, optimizer, generation):
    name = args.algorithm
    n = len(dataset)
    config = CONFIGS[name]()
    math_settings = configure_math(name, config)
    for field, value in dict(
        learning_rate=args.lr,
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        num_generations_per_prompt=args.group_size,
        entropy_coeff=0.0,
        n_epochs=1,
    ).items():
        if hasattr(config, field):
            setattr(config, field, value)
    device = next(model.parameters()).device
    common = dict(model=model, tokenizer=tok, optimizer=optimizer, device=device)
    if name == "star":
        generation.num_return_sequences = 1
        config.generation_batch_size = config.train_batch_size = 1
        config.base_training_steps = n
        STaRTrainer(**common, dataset=dataset, reward_fn=reward_fn, generation_config=generation, config=config).train(
            iterations=1
        )
        return

    def reference():
        return copy.deepcopy(model).requires_grad_(False).eval()

    def backbone():
        # Reuse frozen features for the critic or COPO visit counts.
        revision = getattr(args, "model_revision", "main")
        encoder = AutoModel.from_pretrained(args.model, revision=revision, torch_dtype=torch.float32)
        return encoder.requires_grad_(False).to(device)

    if name in PAIRED:
        pairs = preference_pairs(dataset, solutions, tok, args.seed)
        if name == "copo":
            tok.padding_side = "right"
            score = gsm8k_scorer(
                dataset,
                tok.eos_token,
                getattr(args, "scoring", "legacy") == "strict",
                getattr(args, "format_bonus", None) or 0.0,
            )
            config.batch_size = 1
            config.cfn_batch_size = args.group_size
            trainer = COPOTrainer(
                model=model,
                reference_model=reference(),
                response_scorer=score,
                feature_encoder=backbone(),
                tokenizer=tok,
                dataset=dataset,
                config=config,
                optimizer=optimizer,
                args=COPOTrainerConfig(num_iterations=n, prompts_per_iteration=1),
            )
            for row, pair in zip(dataset, pairs, strict=True):
                start = pair["prompt_length"]
                trainer.algorithm.original_pairs[row["prompt_text"]] = (
                    tok.decode(pair["chosen_input_ids"][start:]),
                    tok.decode(pair["rejected_input_ids"][start:]),
                )
            trainer.train()
            return math_settings
        loop = dict(train_dataset=pairs, args=DPOTrainerConfig(per_device_train_batch_size=1))
        if name == "dpo":
            algorithm = ALGORITHMS[name](model, reference(), optimizer=optimizer, config=config)
            trainer = DPOTrainer(algorithm=algorithm, tokenizer=tok, device=device, **loop)
        elif name == "ipo":
            trainer = IPOTrainer(**common, ref_model=reference(), config=config, **loop)
        else:
            trainer = ORPOTrainer(**common, config=config, **loop)
        trainer.train()
        return
    if name in ("ppo", "vapo"):
        critic = Critic(backbone()).to(device)
        # Start with a neutral baseline for a fresh head on a frozen backbone.
        torch.nn.init.zeros_(critic.value_head.weight)
        common["value_model"] = critic
    if name == "rloo":
        config.num_samples = args.group_size
    if name == "dapo":
        # The controlled tie test supplies its own synthetic reward groups.
        config.use_overlong_punishment = not getattr(args, "controlled_rewards", False)
        config.max_len = max(2, args.max_new_tokens)
        config.cache_len = max(1, config.max_len // 4)
        math_settings.update(max_len=config.max_len, cache_len=config.cache_len)
    if name == "dr_grpo":
        config.kl_coeff = 0.0
        config.max_completion_length = args.max_new_tokens
    if name == "reinforce_pp":
        config.mode = "baseline"
    if name in ("grpo", "gspo", "papo", "kto", "prime", "reinforce_pp", "rloo"):
        common["ref_model"] = reference()
    if name == "prime":
        common["prm_model"] = copy.deepcopy(model)
    trainer = ONLINE[name](**common, dataset=dataset, reward_fn=reward_fn, generation_config=generation, config=config)
    options = {} if name in ("kto", "reinforce_pp") else dict(inspect_every=args.inspect_every, inspect_samples=1)
    trainer.train(steps=n, batch_size=1, log_interval=max(1, n // 16), **options)
    return math_settings
