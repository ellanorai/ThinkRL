"""Align decoder-only generation with the prompt attention mask."""

import torch


def local_rollout(sequences, prompt_mask, group_size, eos_token_id):
    """Keep the first EOS, even when EOS also serves as the padding token."""
    width = prompt_mask.size(1)
    tokens = sequences[:, width:]
    mask = torch.ones_like(tokens, dtype=torch.bool)
    if eos_token_id is not None:
        eos = tokens.eq(eos_token_id)
        mask = (eos.cumsum(1) - eos.long()) == 0
    attention = torch.cat((prompt_mask.repeat_interleave(group_size, dim=0), mask.long()), dim=1)
    labels = torch.full_like(sequences, -100)
    labels[:, width:] = tokens.masked_fill(~mask, -100)
    return {"input_ids": sequences, "attention_mask": attention, "labels": labels, "generated_ids": tokens}


def padded_attention(sequences):
    """Construct attention from lengths, independent of padding token identity."""
    return torch.nn.utils.rnn.pad_sequence([torch.ones_like(row) for row in sequences], batch_first=True)
