"""Load an explicit local reward callback for the online training commands."""

from pathlib import Path
import runpy

import torch


def load_reward_callback(path: Path, *, binary: bool = False):
    """Use the same reward_fn(prompts, completions, **kwargs) convention as GRPO."""
    callback = runpy.run_path(str(path)).get("reward_fn")
    if not callable(callback):
        raise ValueError(f"{path} must define a callable reward_fn")

    def score(prompts, completions, **kwargs):
        with torch.no_grad():
            rewards = torch.as_tensor(callback(prompts, completions, **kwargs), dtype=torch.float32)
        if rewards.shape != (len(completions),) or not torch.isfinite(rewards).all():
            raise ValueError("reward_fn must return one finite score per completion")
        if binary and not ((rewards == 0) | (rewards == 1)).all():
            raise ValueError("PRIME requires binary outcomes (0 or 1)")
        return rewards

    return score
