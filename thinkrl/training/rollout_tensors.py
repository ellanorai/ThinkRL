"""
Rollout tensors shared by the online trainers.

GRPOTrainer (and the DAPO, Dr.GRPO, VAPO, PRIME and PPO trainers built on it),
ReinforcePPTrainer and KTOTrainer each turned generated completions into the
``input_ids`` / ``attention_mask`` / ``labels`` (and, from vLLM, ``old_log_probs``) that the
algorithms train on. Each had its own copy, and the copies shared two bugs:

* Local generation masked only the prompt. ``generate`` pads every completion that stops
  early out to the longest one, and those pad positions stayed in ``labels``, so the loss
  trained on tokens the policy never produced. When the pad token is the EOS token, which
  is what the CLIs set for tokenizers without one, that taught the model to keep emitting
  EOS after it had already stopped.
* vLLM log-probs were written one position early. ``get_log_probs`` puts
  ``log p(labels[t])`` at index ``t`` (#84), so the first generated token's log-prob
  belongs at index ``len(prompt)``, not ``len(prompt) - 1``. Off by one, the importance
  ratio compared each token's new log-prob with its neighbour's old one.

Both are fixed here, once.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def completion_mask_until_eos(generated_ids: torch.Tensor, eos_token_id: int | Sequence[int] | None) -> torch.Tensor:
    """
    Mark the generated tokens a policy actually produced.

    Args:
        generated_ids: ``[N, T]`` tokens after the prompt, as ``generate`` returns them.
        eos_token_id: The id (or ids) generation stopped on. ``None`` keeps every position.

    Returns:
        ``[N, T]`` long tensor: 1 up to and including the first EOS of each row, 0 after it.
        The EOS itself is kept, since stopping is an action the policy took.
    """
    if eos_token_id is None:
        return torch.ones_like(generated_ids, dtype=torch.long)

    eos_ids = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)
    is_eos = torch.isin(generated_ids, torch.tensor(eos_ids, device=generated_ids.device)).long()
    # EOS tokens strictly before each position: 0 means the row has not stopped yet.
    eos_before = torch.cumsum(is_eos, dim=1) - is_eos
    return (eos_before == 0).long()


def build_local_rollout(
    sequences: torch.Tensor,
    prompt_attention_mask: torch.Tensor,
    eos_token_id: int | Sequence[int] | None,
) -> dict[str, torch.Tensor]:
    """
    Build training tensors from a local ``generate`` call.

    Args:
        sequences: ``[N, P + T]`` output of ``generate``: the left-padded prompt followed by
            the completion. Rows are prompt-major when several samples share a prompt.
        prompt_attention_mask: ``[N, P]`` attention mask of the prompts, one row per output
            sequence (repeat it per sample before calling this).
        eos_token_id: The id generation stopped on.

    Returns:
        ``input_ids``, ``attention_mask``, ``labels`` and ``generated_ids``. ``labels`` is
        ``-100`` on the prompt and after each completion's first EOS. ``attention_mask``
        comes from the prompt mask and the completion mask rather than from
        ``sequences != pad_token_id``, which also hid any real token that shares the pad id.
    """
    if sequences.shape[0] != prompt_attention_mask.shape[0]:
        raise ValueError(
            f"{sequences.shape[0]} generated sequences but {prompt_attention_mask.shape[0]} "
            "prompt masks; repeat the prompt mask once per sample before building the rollout."
        )

    prompt_len = prompt_attention_mask.shape[1]
    generated_ids = sequences[:, prompt_len:]
    completion_mask = completion_mask_until_eos(generated_ids, eos_token_id)

    attention_mask = torch.cat(
        [prompt_attention_mask.to(device=sequences.device, dtype=torch.long), completion_mask], dim=1
    )
    labels = sequences.clone()
    labels[:, :prompt_len] = -100
    labels[:, prompt_len:] = labels[:, prompt_len:].masked_fill(completion_mask == 0, -100)

    return {
        "input_ids": sequences,
        "attention_mask": attention_mask,
        "labels": labels,
        "generated_ids": generated_ids,
    }


def build_vllm_rollout(
    prompt_input_ids: torch.Tensor,
    prompt_attention_mask: torch.Tensor,
    generated_token_ids: Sequence[Sequence[int]],
    pad_token_id: int,
    log_probs: Sequence[Sequence[float]] | None = None,
) -> dict[str, torch.Tensor]:
    """
    Build training tensors from completions a vLLM worker returned.

    Args:
        prompt_input_ids: ``[N, P]`` left-padded prompts, one row per completion.
        prompt_attention_mask: ``[N, P]`` their attention mask.
        generated_token_ids: One list of generated token ids per completion. vLLM stops at
            EOS and does not pad, so every id here was produced by the policy.
        pad_token_id: Used to pad ``input_ids``; never used to infer the attention mask.
        log_probs: Optional per-token sampling log-probs, one list per completion. Returned
            as ``old_log_probs`` only when every completion has them.

    Returns:
        ``input_ids``, ``attention_mask``, ``labels`` and ``generated_ids``, right-padded,
        plus ``old_log_probs`` aligned with ``labels`` the way ``get_log_probs`` aligns its
        output: index ``t`` holds ``log p(input_ids[t])``.
    """
    device = prompt_input_ids.device
    num_sequences = prompt_input_ids.shape[0]
    if len(generated_token_ids) != num_sequences:
        raise ValueError(
            f"vLLM returned {len(generated_token_ids)} completions for {num_sequences} prompts."
        )
    use_log_probs = log_probs is not None and len(log_probs) == num_sequences and all(len(lp) > 0 for lp in log_probs)

    full_sequences, labels, masks, generated, old_log_probs = [], [], [], [], []
    for i in range(num_sequences):
        prompt = prompt_input_ids[i][prompt_attention_mask[i] == 1]
        completion = torch.tensor(list(generated_token_ids[i]), dtype=torch.long, device=device)
        full = torch.cat([prompt, completion])

        row_labels = full.clone()
        row_labels[: len(prompt)] = -100

        full_sequences.append(full)
        labels.append(row_labels)
        masks.append(torch.ones(len(full), dtype=torch.long, device=device))
        generated.append(completion)

        if use_log_probs:
            assert log_probs is not None
            row_log_probs = torch.zeros(len(full), dtype=torch.float, device=device)
            values = torch.tensor(list(log_probs[i]), dtype=torch.float, device=device)
            count = min(len(values), len(completion))
            # The first generated token sits at index len(prompt), and so does its log-prob.
            row_log_probs[len(prompt) : len(prompt) + count] = values[:count]
            old_log_probs.append(row_log_probs)

    def pad(rows: list[torch.Tensor], value: float | int) -> torch.Tensor:
        return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=value)

    result = {
        "input_ids": pad(full_sequences, pad_token_id),
        "attention_mask": pad(masks, 0),
        "labels": pad(labels, -100),
        "generated_ids": pad(generated, pad_token_id),
    }
    if use_log_probs:
        result["old_log_probs"] = pad(old_log_probs, 0.0)
    return result
