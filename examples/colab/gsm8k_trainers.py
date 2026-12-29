"""Adapt GSM8K train rows to each dedicated ThinkRL trainer."""

import copy
from decimal import Decimal
import json
from pathlib import Path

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


def load_pairs_jsonl(path):
    """Load precomputed on-policy preference pairs and fail loudly on invalid entries."""
    pairs = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        prompt_length = int(row["prompt_length"])
        for side in ("chosen", "rejected"):
            ids = list(row[f"{side}_input_ids"])
            mask = list(row[f"{side}_attention_mask"])
            if len(ids) != len(mask) or len(ids) <= prompt_length:
                raise ValueError(f"Invalid {side} pair length at {path}:{line_no}")
            row[f"{side}_input_ids"] = ids
            row[f"{side}_attention_mask"] = mask
        if row["chosen_input_ids"] == row["rejected_input_ids"]:
            raise ValueError(f"Identical chosen and rejected tokens at {path}:{line_no}")
        pairs.append(
            {
                "prompt_length": prompt_length,
                "chosen_input_ids": row["chosen_input_ids"],
                "chosen_attention_mask": row["chosen_attention_mask"],
                "rejected_input_ids": row["rejected_input_ids"],
                "rejected_attention_mask": row["rejected_attention_mask"],
            }
        )
    if not pairs:
        raise ValueError(f"No preference pairs found in {path}")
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
        config.warmup_steps = 0  # Keep the fixed learning rate of the original benchmark.
        STaRTrainer(**common, dataset=dataset, reward_fn=reward_fn, generation_config=generation, config=config).train(
            iterations=1
        )
        return

    def reference():
        return copy.deepcopy(model).requires_grad_(False).eval()

    def backbone(dtype=torch.float32):
        # Reuse frozen features for the critic or COPO visit counts.
        revision = getattr(args, "model_revision", "main")
        encoder = AutoModel.from_pretrained(args.model, revision=revision, torch_dtype=dtype)
        return encoder.requires_grad_(False).to(device)

    grad_accum = int(getattr(args, "grad_accum", None) or 1)
    if grad_accum < 1:
        raise ValueError("grad_accum must be positive")
    if name in ("dpo", "ipo", "orpo"):
        config.gradient_accumulation_steps = grad_accum
        math_settings["gradient_accumulation_steps"] = grad_accum
    if name == "ipo":
        if getattr(args, "ipo_tau", None) is not None:
            config.tau = float(args.ipo_tau)
        if getattr(args, "ipo_length_norm", False):
            config.length_normalization = True
        math_settings.update(tau=config.tau, length_normalization=config.length_normalization)
    if name in ("ppo", "vapo") and getattr(args, "value_lr", None) is not None:
        config.value_lr = float(args.value_lr)
        math_settings["value_lr"] = config.value_lr
    if name == "ppo":
        if getattr(args, "ppo_epochs", None) is not None:
            config.n_epochs = int(args.ppo_epochs)
        if getattr(args, "ppo_mini_batch", None) is not None:
            config.batch_size = int(args.ppo_mini_batch)
        math_settings.update(n_epochs=config.n_epochs, mini_batch_size=config.batch_size)

    if name in PAIRED:
        pairs_path = getattr(args, "pairs_jsonl", None)
        if pairs_path is not None and name != "copo":
            pairs = load_pairs_jsonl(pairs_path)
            math_settings.update(pairs_source="on_policy_jsonl", pair_count=len(pairs))
        else:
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
            update_ref_every = getattr(args, "copo_update_ref_every", None)
            if update_ref_every is not None:
                config.update_reference_every = int(update_ref_every)
            use_original = not getattr(args, "copo_no_original_pairs", False)
            encoder_dtype = torch.float16 if getattr(args, "encoder_fp16", False) else torch.float32
            math_settings.update(
                update_reference_every=config.update_reference_every,
                use_original_pairs=use_original,
                encoder_dtype=str(encoder_dtype).removeprefix("torch."),
            )
            trainer = COPOTrainer(
                model=model,
                reference_model=reference(),
                response_scorer=score,
                feature_encoder=backbone(dtype=encoder_dtype),
                tokenizer=tok,
                dataset=dataset,
                config=config,
                optimizer=optimizer,
                args=COPOTrainerConfig(num_iterations=n, prompts_per_iteration=1),
            )
            if use_original:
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
        return math_settings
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
    rollout_batch = int(getattr(args, "rollout_batch_size", None) or 1)
    if rollout_batch < 1:
        raise ValueError("rollout_batch_size must be positive")
    train_steps = max(1, n // rollout_batch)
    if name in ("ppo", "vapo") and rollout_batch != 1:
        math_settings.update(rollout_batch_size=rollout_batch, rollout_steps=train_steps)
    options = {} if name in ("kto", "reinforce_pp") else dict(inspect_every=args.inspect_every, inspect_samples=1)
    trainer.train(steps=train_steps, batch_size=rollout_batch, log_interval=max(1, train_steps // 16), **options)
    return math_settings
