"""Accumulate policy gradients and average partial groups before clipping."""

import torch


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
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.clip or float("inf"), error_if_nonfinite=True
        )
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.pending = 0
        return float(norm)
