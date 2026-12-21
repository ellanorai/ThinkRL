"""Accumulate policy gradients and average partial groups before clipping."""

import torch


def center_group_rewards(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    """Center each prompt in fp32. Constant groups must give exactly zero.

    Subtract the first reward before averaging so rounding the mean of repeated
    fractional scores cannot introduce a spurious advantage.
    """
    groups = rewards.float().reshape(-1, group_size)
    shifted = groups - groups[:, :1]
    return shifted - shifted.mean(dim=1, keepdim=True)


def step_policy(model, optimizer, clip: float) -> float:
    """Step only for a nonzero final gradient, including any auxiliary losses.

    A zero reward spread can still give a KL or entropy gradient. Conversely,
    stepping AdamW with all-zero gradients still applies momentum and decay.
    Check after backward and any accumulation or DDP synchronization.
    """
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), clip if clip > 0 else float("inf"), error_if_nonfinite=True
    ).item()
    if norm > 0:
        optimizer.step()
    return norm


class PolicyUpdate:
    def __init__(self, model, optimizer, accumulation, clip):
        if accumulation < 1 or clip < 0:
            raise ValueError("Invalid gradient accumulation or clipping setting")
        self.model = model
        self.optimizer = optimizer
        self.accumulation = accumulation
        self.clip = clip
        self.pending = 0

    def backward(self, loss):
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite policy loss")
        if not self.pending:
            self.optimizer.zero_grad()
        loss.backward()
        self.pending += 1
        return self.flush() if self.pending == self.accumulation else 0.0

    def flush(self):
        if not self.pending:
            return 0.0
        for param in self.model.parameters():
            if param.grad is not None:
                param.grad.div_(self.pending)
        norm = step_policy(self.model, self.optimizer, self.clip)
        self.optimizer.zero_grad()
        self.pending = 0
        return float(norm)
