"""Small CPU regressions. The reward-device test also runs on CUDA when visible."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from thinkrl import algorithms
from thinkrl.cli.reward_callback import model_reward
from thinkrl.config import ThinkRLConfig
from thinkrl.integration.vllm_client import VLLMClient
from thinkrl.training.kto_trainer import KTOTrainer
from thinkrl.training.star_trainer import STaRTrainer


@pytest.mark.parametrize("name", ["gspo", "papo"])
def test_inherited_fields(name):
    options = dict(name=name, learning_rate=0.00023, group_size=7, beta=0.17)
    cfg = ThinkRLConfig.from_dict({"algorithm": options})
    assert isinstance(cfg.algorithm, algorithms.get_config(name))
    assert options.items() <= cfg.to_dict()["algorithm"].items()


@pytest.mark.parametrize("name", ["dpo", "ipo", "dapo"])
def test_factory_uses_base_optimizer(name):
    factory = getattr(algorithms, "create_" + name)
    config = algorithms.get_config(name)(learning_rate=0.00023)
    model = torch.nn.Linear(3, 2)
    ref = torch.nn.Linear(3, 2)
    assert factory(model, ref, config=config).optimizer.param_groups[0]["lr"] == config.learning_rate
    with pytest.raises(ValueError, match="float16"):
        factory(model.half(), ref, config=config)


def test_hinge_saturates_above_margin():
    config = algorithms.get_config("dpo")(loss_type="hinge", beta=0.5)
    algo = algorithms.create_dpo(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2), config=config)
    chosen = torch.tensor([1.0, 3.0], requires_grad=True)
    zeros = torch.zeros(2)
    loss, _ = algo.loss_fn(chosen, zeros, zeros, zeros)
    loss.backward()
    assert loss.item() == 0.25
    assert chosen.grad.tolist() == [-0.25, 0.0]


def test_reward_device_and_suffix():
    class Model(torch.nn.Module):
        config = SimpleNamespace(max_position_embeddings=6)

        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.ones(1))

        def forward(self, input_ids, attention_mask):
            assert input_ids.device == attention_mask.device == self.weight.device
            assert input_ids.is_cuda == torch.cuda.is_available()
            assert not self.training and not torch.is_grad_enabled()
            return input_ids[:, -1] * self.weight

    def tokenize(texts, **kwargs):
        assert texts == ["123456789"]
        assert tokenize.truncation_side == "left"
        assert kwargs["max_length"] == 6
        ids = torch.arange(4, 10).view(1, 6)
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids), token_type_ids=ids)

    assert model_reward(Model(), tokenize, 4, 5)(["1234"], ["56789"]).item() == 9


def test_single_nccl_init(monkeypatch):
    nccl = Mock()
    group = Mock()
    monkeypatch.setitem(
        sys.modules, "vllm.distributed.device_communicators.pynccl", SimpleNamespace(PyNcclCommunicator=nccl)
    )
    monkeypatch.setitem(sys.modules, "vllm.distributed.utils", SimpleNamespace(StatelessProcessGroup=group))
    client = VLLMClient()
    for _ in range(2):
        client.init_weight_sync(torch.device("cpu"))
    nccl.assert_called_once()
    group.create.assert_called_once()


def test_kto_requests_token_ids():
    client = Mock()
    client.generate.return_value = dict(text=["ok"], token_ids=[[3, 0]])
    trainer = SimpleNamespace(
        device="cpu",
        use_vllm=True,
        vllm_client=client,
        generation_config=SimpleNamespace(num_return_sequences=1, max_new_tokens=2, temperature=1.0),
        tokenizer=SimpleNamespace(pad_token_id=0),
    )
    result = KTOTrainer.make_experience(
        trainer, dict(prompt_text=["a"], input_ids=torch.tensor([[0, 1]]), attention_mask=torch.tensor([[0, 1]]))
    )
    assert client.generate.call_args.kwargs["return_logprobs"]
    assert result["labels"].tolist() == [[-100, 3, 0]]
    assert result["attention_mask"].tolist() == [[1, 1, 1]]


def test_star_warmup():
    rates = []
    group = {"lr": 0.2}

    def step(batch):
        rates.append(group["lr"])
        return {"loss_val": 0.1}

    trainer = SimpleNamespace(
        device="cpu",
        model=Mock(),
        tokenizer=SimpleNamespace(pad_token_id=0),
        config=SimpleNamespace(base_training_steps=3, step_scaling_factor=1, train_batch_size=1, warmup_steps=2),
        algorithm=SimpleNamespace(optimizer=SimpleNamespace(param_groups=[group]), training_step=step),
    )
    STaRTrainer.fine_tune(trainer, [{"input_ids": torch.tensor([1]), "labels": torch.tensor([1])}], 0)
    assert rates == [0.1, 0.2, 0.2]
    assert group["lr"] == 0.2


def test_templates_map_to_command_options():
    from pathlib import Path

    import typer
    import yaml

    from thinkrl.cli.config_args import training_args
    from thinkrl.cli.main import TRAINABLE_FROM_CONFIG, app

    seen = set()
    commands = typer.main.get_command(app).commands
    for path in (Path(__file__).resolve().parents[1] / "configs/algos").glob("*_config.yaml"):
        data = yaml.safe_load(path.read_text(encoding="utf8"))
        data["data"]["dataset"] = "sample"
        if "reward_fn" in data.get("cli", {}):
            data["cli"]["reward_fn"] = __file__
        cfg = ThinkRLConfig.from_dict(data)
        seen.add(cfg.algorithm.name)
        name = cfg.algorithm.name.replace("_", "-")
        args = training_args(app, name, cfg, data)
        with commands[name].make_context(name, args[1:]) as context:
            assert context.params["dataset"] == "sample"
            assert context.params["learning_rate"] == (
                cfg.cli["learning_rate"] if name == "prime" else cfg.algorithm.learning_rate
            )
            assert "lora_r" in context.params
    assert seen == TRAINABLE_FROM_CONFIG
