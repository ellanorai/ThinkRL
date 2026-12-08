"""Rollout tensors for the online trainers: what gets trained on, and against what.

Three bugs, each checked on a real (tiny, random) GPT-2 rather than a mocked generate(),
because the mocks are why none of them were caught:

* Local generation left the padding after each completion's EOS inside ``labels``, so the
  loss trained on tokens the policy never produced.
* vLLM log-probs were written one position early, so the first-epoch importance ratio
  compared each token's new log-prob with its neighbour's old one.
* ReinforcePPTrainer repeated each prompt G times and also asked generate() for G samples
  per row, producing G*G completions per prompt; baseline mode, the CLI default, then
  crashed against G rewards, after the reward tensor had been silently truncated to fit.
"""

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from thinkrl.algorithms.grpo import GRPOConfig
from thinkrl.algorithms.reinforce_pp import REINFORCEPPConfig
from thinkrl.training.grpo_trainer import GRPOTrainer
from thinkrl.training.reinforce_pp_trainer import ReinforcePPTrainer
from thinkrl.training.rollout_tensors import build_local_rollout, build_vllm_rollout, completion_mask_until_eos


VOCAB, PAD, EOS = 8, 0, 1
PROMPT_LEN = 3


class _Tokenizer:
    pad_token_id = PAD
    eos_token_id = EOS
    pad_token = "<pad>"
    eos_token = "<eos>"
    padding_side = "left"

    def batch_decode(self, ids, skip_special_tokens=True):
        return [" ".join(str(int(t)) for t in row if int(t) not in (PAD, EOS)) for row in ids]


def _model(seed=0):
    torch.manual_seed(seed)
    # A small vocabulary, so EOS is sampled often and completions stop at different lengths.
    config = GPT2Config(
        vocab_size=VOCAB, n_positions=64, n_embd=16, n_layer=2, n_head=2, eos_token_id=EOS, pad_token_id=PAD
    )
    return GPT2LMHeadModel(config)


def _prompts(num_prompts=2):
    return {
        "prompt_text": [f"p{i}" for i in range(num_prompts)],
        "input_ids": torch.randint(2, VOCAB, (num_prompts, PROMPT_LEN)),
        "attention_mask": torch.ones(num_prompts, PROMPT_LEN, dtype=torch.long),
    }


def _random_reward(prompts, completions, **kwargs):
    return torch.rand(len(completions))


def _grpo_trainer(group_size=4, model=None):
    trainer = GRPOTrainer(
        model=model or _model(),
        tokenizer=_Tokenizer(),
        dataset=None,
        reward_fn=_random_reward,
        config=GRPOConfig(group_size=group_size, beta=0.0),
        device="cpu",
    )
    trainer.generation_config.max_new_tokens = 12
    return trainer


def _reinforce_trainer(group_size=4, model=None, reward_fn=_random_reward, dataset=None):
    trainer = ReinforcePPTrainer(
        model=model or _model(),
        ref_model=_model(),
        tokenizer=_Tokenizer(),
        dataset=dataset,
        reward_fn=reward_fn,
        config=REINFORCEPPConfig(mode="baseline", group_size=group_size, learning_rate=1e-3),
        device="cpu",
    )
    trainer.generation_config.max_new_tokens = 12
    return trainer


def _assert_nothing_after_eos_is_trained(rollout):
    labels = rollout["labels"]
    stopped_early = 0
    for row in range(labels.shape[0]):
        completion = rollout["input_ids"][row, PROMPT_LEN:]
        hits = (completion == EOS).nonzero()
        if len(hits) == 0:
            continue
        first_eos = PROMPT_LEN + int(hits[0])
        assert labels[row, first_eos] == EOS, "the EOS the policy chose must stay in the loss"
        assert (labels[row, first_eos + 1 :] == -100).all(), f"row {row} trains on tokens after its EOS"
        assert (rollout["attention_mask"][row, first_eos + 1 :] == 0).all()
        if first_eos + 1 < labels.shape[1]:
            stopped_early += 1
    # Otherwise the check above proved nothing.
    assert stopped_early > 0, "no completion stopped early; pick another seed"


# --- the helpers ---------------------------------------------------------------------


def test_completion_mask_keeps_the_first_eos_and_drops_what_follows():
    generated = torch.tensor([[4, 5, EOS, PAD, PAD], [4, EOS, 5, EOS, 6], [4, 5, 6, 7, 4], [EOS, PAD, PAD, PAD, PAD]])

    mask = completion_mask_until_eos(generated, EOS)

    assert mask.tolist() == [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]]


def test_completion_mask_accepts_several_eos_ids_and_none():
    generated = torch.tensor([[4, 7, 5, 6]])

    assert completion_mask_until_eos(generated, [6, 7]).tolist() == [[1, 1, 0, 0]]
    assert completion_mask_until_eos(generated, None).tolist() == [[1, 1, 1, 1]]


def test_local_rollout_masks_prompt_padding_and_post_eos_padding():
    # Left-padded prompt (one pad), then a completion that stops after two tokens. The pad
    # id doubles as EOS here, as it does when the CLI sets pad_token = eos_token.
    sequences = torch.tensor([[EOS, 5, 6, 4, EOS, EOS, EOS]])
    prompt_mask = torch.tensor([[0, 1, 1]])

    rollout = build_local_rollout(sequences, prompt_mask, eos_token_id=EOS)

    assert rollout["labels"].tolist() == [[-100, -100, -100, 4, EOS, -100, -100]]
    assert rollout["attention_mask"].tolist() == [[0, 1, 1, 1, 1, 0, 0]]


def test_local_rollout_refuses_a_prompt_mask_that_was_not_repeated_per_sample():
    with pytest.raises(ValueError, match="repeat the prompt mask"):
        build_local_rollout(torch.zeros(4, 6, dtype=torch.long), torch.ones(2, 3, dtype=torch.long), EOS)


def test_vllm_rollout_puts_each_log_prob_on_its_own_token():
    prompts = torch.tensor([[0, 5, 6], [7, 5, 6]])
    mask = torch.tensor([[0, 1, 1], [1, 1, 1]])

    rollout = build_vllm_rollout(prompts, mask, [[4, 3, EOS], [2]], pad_token_id=PAD, log_probs=[[-1.0, -2.0, -3.0], [-4.0]])

    # Row 0: prompt [5, 6] at 0..1, so the first generated token and its log-prob are at 2.
    assert rollout["input_ids"][0].tolist() == [5, 6, 4, 3, EOS]
    assert rollout["old_log_probs"][0].tolist() == [0.0, 0.0, -1.0, -2.0, -3.0]
    assert rollout["labels"][0].tolist() == [-100, -100, 4, 3, EOS]
    # Row 1 is shorter and right-padded; the mask comes from lengths, not from the pad id.
    assert rollout["input_ids"][1].tolist() == [7, 5, 6, 2, PAD]
    assert rollout["old_log_probs"][1].tolist() == [0.0, 0.0, 0.0, -4.0, 0.0]
    assert rollout["attention_mask"].tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]


# --- the trainers, local generation ----------------------------------------------------


def test_grpo_local_rollout_does_not_train_on_padding_after_eos():
    trainer = _grpo_trainer(group_size=8)
    torch.manual_seed(1)

    rollout = trainer.make_experience(_prompts(num_prompts=2))

    assert rollout["input_ids"].shape[0] == 2 * 8
    _assert_nothing_after_eos_is_trained(rollout)


def test_reinforce_pp_samples_group_size_completions_per_prompt_not_its_square():
    trainer = _reinforce_trainer(group_size=4)
    torch.manual_seed(1)

    rollout = trainer.make_experience(_prompts(num_prompts=2))

    assert rollout["input_ids"].shape[0] == 2 * 4
    _assert_nothing_after_eos_is_trained(rollout)


# --- the trainers, vLLM generation -----------------------------------------------------


class _FakeVLLM:
    """Returns completions sampled from the policy itself, with the policy's own log-probs,
    which is what an up-to-date vLLM worker returns. Correctly aligned, the first-epoch
    importance ratio on every generated token is then exactly 1."""

    def __init__(self, model, prompt_ids, group_size, lengths):
        self.model = model.eval()
        self.token_ids, self.log_probs = [], []
        torch.manual_seed(3)
        for row, prompt in enumerate(prompt_ids.repeat_interleave(group_size, dim=0)):
            length = lengths[row % len(lengths)]
            with torch.no_grad():
                full = model.generate(
                    prompt[None],
                    attention_mask=torch.ones(1, len(prompt), dtype=torch.long),
                    max_new_tokens=length,
                    min_new_tokens=length,
                    do_sample=True,
                    pad_token_id=PAD,
                    eos_token_id=None,
                )
                logits = model(full).logits
            log_probs = torch.log_softmax(logits[0, :-1], -1).gather(-1, full[0, 1:, None]).squeeze(-1)
            self.token_ids.append(full[0, len(prompt) :].tolist())
            self.log_probs.append(log_probs[len(prompt) - 1 :].tolist())

    def generate(self, prompts, params, return_logprobs=True):
        return {"text": ["x"] * len(prompts), "token_ids": self.token_ids, "log_probs": self.log_probs}


@pytest.mark.parametrize("make_trainer", [_grpo_trainer, _reinforce_trainer], ids=["grpo", "reinforce_pp"])
def test_vllm_old_log_probs_line_up_with_the_policys_own(make_trainer):
    model = _model()
    trainer = make_trainer(group_size=2, model=model)
    prompts = _prompts(num_prompts=2)
    trainer.use_vllm = True
    # Different lengths, so right padding is exercised as well.
    trainer.vllm_client = _FakeVLLM(model, prompts["input_ids"], group_size=2, lengths=[6, 3, 5, 2])

    rollout = trainer.make_experience(prompts)
    with torch.no_grad():
        outputs = model.eval()(input_ids=rollout["input_ids"], attention_mask=rollout["attention_mask"])
        new_log_probs = trainer.algorithm.get_log_probs(outputs, rollout["labels"])

    mask = rollout["labels"] != -100
    gap = (new_log_probs - rollout["old_log_probs"])[mask].abs().max().item()
    assert gap < 1e-4, f"old_log_probs are misaligned with the tokens they belong to (max gap {gap:.3f})"


# --- the training loops ----------------------------------------------------------------


def _dataset(n=8):
    torch.manual_seed(0)
    return [
        {
            "prompt_text": f"p{i}",
            "input_ids": torch.randint(2, VOCAB, (PROMPT_LEN,)),
            "attention_mask": torch.ones(PROMPT_LEN, dtype=torch.long),
        }
        for i in range(n)
    ]


def test_reinforce_pp_baseline_mode_completes_training_steps():
    """The CLI default. It crashed on the first step with a G*G vs G shape mismatch."""
    trainer = _reinforce_trainer(group_size=2, dataset=_dataset())

    trainer.train(steps=2, batch_size=2, log_interval=100)


def test_reinforce_pp_refuses_a_reward_per_prompt_instead_of_per_completion():
    def one_reward_per_prompt(prompts, completions, **kwargs):
        return torch.zeros(len(completions) // 2)

    trainer = _reinforce_trainer(group_size=2, dataset=_dataset(), reward_fn=one_reward_per_prompt)

    with pytest.raises(ValueError, match="one reward per completion"):
        trainer.train(steps=1, batch_size=2, log_interval=100)


class _RecordingLogger:
    def __init__(self):
        self.calls = []

    def log(self, metrics, step):
        self.calls.append((step, dict(metrics)))


def test_grpo_training_metrics_reach_the_metric_logger():
    trainer = _grpo_trainer(group_size=2)
    trainer.dataset = _dataset()
    logger = _RecordingLogger()

    trainer.train(steps=3, batch_size=2, log_interval=100, metric_logger=logger)

    assert [step for step, _ in logger.calls] == [0, 1, 2]
    assert {"train/loss", "train/rollout_reward_mean"} <= set(logger.calls[0][1])
