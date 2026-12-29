"""Exercise all registered policies with small local transformers and synthetic feedback."""

import copy

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
import torch
from transformers import GenerationConfig, GPT2Config, GPT2LMHeadModel, GPT2Model, PreTrainedTokenizerFast

from thinkrl.algorithms import ALGORITHMS, CONFIGS
from thinkrl.models.actor import Actor
from thinkrl.models.critic import Critic
from thinkrl.models.loader import get_model
from thinkrl.models.reward_model import RewardModel
from thinkrl.training.copo_trainer import COPOTrainer, COPOTrainerConfig
from thinkrl.training.dapo_trainer import DAPOTrainer
from thinkrl.training.dpo_trainer import DPOTrainer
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
from thinkrl.training.rm_trainer import RMTrainer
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
SUPPORTED = [*ONLINE, "dpo", "ipo", "copo", "orpo", "star"]


def test_registry_coverage():
    assert set(ALGORITHMS.values()) == {ALGORITHMS[n] for n in SUPPORTED}


def feedback(prompts, completions, **kwargs):
    assert len(prompts) == len(completions)
    return torch.arange(len(prompts)).float() % 2


@pytest.mark.parametrize("name", SUPPORTED)
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_policy_update(name, device, tmp_path):
    torch.manual_seed(42)
    vocab = {f"word{i}": i for i in range(32)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="word1"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="word0", eos_token="word1", model_max_length=64)
    cfg = GPT2Config(
        n_layer=1,
        n_head=1,
        n_embd=16,
        vocab_size=32,
        n_positions=64,
        eos_token_id=1,
        bos_token_id=1,
        pad_token_id=0,
        resid_pdrop=0,
        embd_pdrop=0,
        attn_pdrop=0,
    )
    model = Actor(GPT2LMHeadModel(cfg))
    if name not in ONLINE:
        model.to(device)
    ref = copy.deepcopy(model).eval().requires_grad_(False)
    before = model.model.transformer.wte.weight.detach().to(device).clone()
    data = [
        {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
            "prompt_text": tok.decode(ids),
        }
        for ids in ([2, 3], [4, 5, 6])
    ]
    pairs = [
        {
            "chosen_input_ids": [2, 3, 4],
            "chosen_attention_mask": [1, 1, 1],
            "rejected_input_ids": [2, 3, 5, 6],
            "rejected_attention_mask": [1, 1, 1, 1],
            "prompt_length": 2,
        }
    ]
    if name in ONLINE:
        config = CONFIGS[name]()
        if hasattr(config, "group_size"):
            config.group_size = 2
        if name == "reinforce_pp":
            config.gradient_accumulation_steps = 4
        if name == "rloo":
            config.num_samples = 2
        if name == "prime":
            config.num_generations_per_prompt = 2
        extra = {"value_model": Critic(GPT2Model(cfg))} if name in ("ppo", "vapo") else {}
        trainer = ONLINE[name](
            model=model,
            ref_model=ref,
            tokenizer=tok,
            dataset=data,
            reward_fn=feedback,
            device=device,
            generation_config=GenerationConfig(
                max_new_tokens=4, do_sample=True, top_k=0, num_return_sequences=2, pad_token_id=0, eos_token_id=1
            ),
            config=config,
            **extra,
        )
        auxiliary = extra.get("value_model", getattr(trainer.algorithm, "prm_model", None))
        if auxiliary is not None:
            old_aux = [param.detach().clone() for param in auxiliary.parameters()]
        if name == "grpo":
            from unittest.mock import Mock

            sink = Mock()
            trainer.train(steps=1, batch_size=2, metric_logger=sink)
            sink.log.assert_called_once()
            assert "train/loss" in sink.log.call_args.args[0]
        else:
            metrics = trainer.train(steps=1, batch_size=2)
            if name == "prime":
                assert "loss" in metrics and torch.isfinite(torch.tensor(metrics["loss"]))
        if auxiliary is not None:
            assert any(not torch.equal(a, b) for a, b in zip(old_aux, auxiliary.parameters(), strict=True))
    elif name in ("dpo", "ipo", "orpo"):
        common = dict(tokenizer=tok, train_dataset=pairs, device=device)
        if name == "orpo":
            trainer = ORPOTrainer(model=model, **common)
        elif name == "ipo":
            trainer = IPOTrainer(model=model, ref_model=ref, **common)
        else:
            trainer = DPOTrainer(algorithm=ALGORITHMS[name](model, ref), **common)
        trainer.train()
    elif name == "copo":
        reward = RewardModel(GPT2Model(cfg)).to(device)
        initial_head = reward.reward_head.weight.detach().clone()
        rm = RMTrainer(model=reward, tokenizer=tok, train_dataset=pairs, device=device)
        rm.train()
        assert not torch.equal(initial_head, reward.reward_head.weight)
        rm.save_model(str(tmp_path))
        learned = get_model(str(tmp_path), "reward", require_reward_head=True, bf16=False).to(device)
        torch.testing.assert_close(learned.reward_head.weight, reward.reward_head.weight)
        COPOTrainer(
            model=model,
            reference_model=ref,
            reward_model=learned,
            tokenizer=tok,
            dataset=data,
            config=CONFIGS[name](max_new_tokens=4, cfn_batch_size=2),
            args=COPOTrainerConfig(num_iterations=1, prompts_per_iteration=2),
        ).train()
    elif name == "star":
        STaRTrainer(
            model=model,
            tokenizer=tok,
            dataset=data,
            reward_fn=feedback,
            device=device,
            config=CONFIGS[name](base_training_steps=1, train_batch_size=1),
            generation_config=GenerationConfig(max_new_tokens=4, do_sample=True, pad_token_id=0, eos_token_id=1),
        ).train(iterations=1)
    after = model.model.transformer.wte.weight
    assert after.device.type == device
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert not torch.equal(before, after)
    assert torch.equal(before, ref.model.transformer.wte.weight) or name == "copo"


def test_first_eos_is_an_action_and_later_padding_is_ignored():
    from thinkrl.training.rollout_masks import local_rollout

    batch = local_rollout(torch.tensor([[1, 4, 5, 1, 1], [1, 4, 1, 1, 1]]), torch.tensor([[0, 1]]), 2, 1)
    assert batch["attention_mask"].tolist() == [[0, 1, 1, 1, 0], [0, 1, 1, 0, 0]]
    assert batch["labels"].tolist() == [[-100, -100, 5, 1, -100], [-100, -100, 1, -100, -100]]
