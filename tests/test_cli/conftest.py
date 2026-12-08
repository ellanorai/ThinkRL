import pytest


@pytest.fixture
def reward_args(tmp_path):
    """Every RL command refuses to train without a reward, rather than falling back to length."""
    path = tmp_path / "reward.py"
    path.write_text("import torch\n\ndef reward_fn(prompts, completions, **kwargs):\n    return torch.zeros(len(completions))\n")
    return ["--reward-fn", f"{path}:reward_fn"]
