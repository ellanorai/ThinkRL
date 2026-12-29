"""Load an explicit local reward callback for the online training commands."""

from pathlib import Path
import runpy

import torch


def exact_answer_reward(prompts, completions, targets=None, **kwargs):
    """Match a complete answer or its final GSM8K answer field."""
    if targets is None or len(targets) != len(completions):
        raise ValueError("Supply a nonempty target per completion or use --reward-fn")

    def final(value):
        return str(value).rsplit("####", 1)[-1].strip()

    if any(t is None or not final(t) for t in targets):
        raise ValueError("Missing target. Check --target-column or supply --reward-fn")
    return torch.tensor([final(c) == final(t) for c, t in zip(completions, targets, strict=True)], dtype=torch.float32)


def load_reward_callback(path: Path | str, *, binary: bool = False):
    """Use the same reward_fn(prompts, completions, **kwargs) convention as GRPO."""
    # Only a suffix after a Python filename denotes a function. Preserve Windows drives.
    filename, _, suffix = str(path).rpartition(":")
    func = "reward_fn"
    if filename.endswith(".py"):
        path, func = filename, suffix
    callback = runpy.run_path(str(path)).get(func)
    if not callable(callback):
        raise ValueError(f"{path} must define a callable {func}")

    def score(prompts, completions, **kwargs):
        with torch.no_grad():
            rewards = torch.as_tensor(callback(prompts, completions, **kwargs), dtype=torch.float32)
        if rewards.shape != (len(completions),) or not torch.isfinite(rewards).all():
            raise ValueError("reward_fn must return one finite score per completion")
        if binary and not ((rewards == 0) | (rewards == 1)).all():
            raise ValueError("PRIME requires binary outcomes (0 or 1)")
        return rewards

    return score


def model_reward(model, tokenizer, prompt_limit: int, response_limit: int):
    """Score complete sequences on the reward model device, keeping the answer on overflow."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    tokenizer.truncation_side = "left"
    limit = prompt_limit + response_limit
    config = getattr(getattr(model, "model", model), "config", None)
    for cap in (getattr(config, "max_position_embeddings", None), getattr(tokenizer, "model_max_length", None)):
        if isinstance(cap, int) and cap > 0:
            limit = min(limit, cap)

    @torch.no_grad()
    def score(prompts, completions, **kwargs):
        texts = [p + c for p, c in zip(prompts, completions, strict=True)]
        encoded = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=limit)
        return model(input_ids=encoded["input_ids"].to(device), attention_mask=encoded["attention_mask"].to(device))

    return score
