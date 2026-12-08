"""Flags that crashed, misrendered, ran remote code unasked, or were silently ignored."""

from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from thinkrl.cli.main import app
from thinkrl.cli.options import SYSTEM_PROMPT_PRESETS


runner = CliRunner()

GRPO = ["grpo", "--model", "gpt2", "--ref-model", "gpt2", "--dataset", "fake_dataset"]
RPP = ["reinforce-pp", "--model", "gpt2", "--ref-model", "gpt2", "--dataset", "fake_dataset"]


@pytest.fixture(autouse=True)
def mock_distributed():
    with patch("thinkrl.utils.distributed_util.init_distributed"), patch(
        "thinkrl.utils.distributed_util.get_local_rank", return_value=0
    ):
        yield


@pytest.fixture
def mock_get_model():
    with patch("thinkrl.models.loader.get_model") as mock:
        yield mock


@pytest.fixture
def mock_dataset():
    with patch("thinkrl.data.datasets.RLHFDataset") as mock:
        mock.return_value.__len__.return_value = 100
        yield mock


@pytest.fixture
def mock_tokenizer():
    with patch("transformers.AutoTokenizer") as mock:
        mock.from_pretrained.return_value.pad_token = "<eos>"
        yield mock


@pytest.fixture
def grpo_trainer():
    with patch("thinkrl.training.grpo_trainer.GRPOTrainer") as mock:
        yield mock


@pytest.fixture
def rpp_trainer():
    with patch("thinkrl.training.reinforce_pp_trainer.ReinforcePPTrainer") as mock:
        yield mock


def _types_and_kwargs(get_model):
    return {kw["model_type"]: kw for _, kw in get_model.call_args_list}


# --lora-init ---------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["grpo", "reinforce-pp", "kto", "star"])
def test_lora_init_help_lists_values_peft_accepts(command):
    """'garbage' made PEFT raise after the base model loaded; Rich ate the '[n]'."""
    result = runner.invoke(app, [command, "--help"], env={"COLUMNS": "300", "TERMINAL_WIDTH": "300"})

    assert result.exit_code == 0
    assert "garbage" not in result.output
    assert "pissa_niter_[n]" in result.output
    assert "gaussian" in result.output


@pytest.mark.parametrize("value", ["default", "gaussian", "pissa", "pissa_niter_4"])
def test_every_advertised_lora_init_builds_a_peft_model(value):
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    config = transformers.GPT2Config(n_layer=1, n_head=2, n_embd=8, vocab_size=16, n_positions=16)
    model = transformers.GPT2LMHeadModel(config)
    init = True if value == "default" else value
    peft.get_peft_model(model, peft.LoraConfig(r=2, init_lora_weights=init, target_modules=["c_attn"], fan_in_fan_out=True))


def test_grpo_reference_model_gets_no_lora_settings(grpo_trainer, mock_get_model, mock_dataset, mock_tokenizer, reward_args):
    result = runner.invoke(app, [*GRPO, *reward_args, "--lora-r", "8", "--lora-init", "pissa"])

    assert result.exit_code == 0, result.output
    kwargs = _types_and_kwargs(mock_get_model)
    assert kwargs["actor"]["lora_init_type"] == "pissa"
    assert "lora_init_type" not in kwargs["ref"]


# --trust-remote-code -------------------------------------------------------------------


def test_reinforce_pp_does_not_run_remote_code_unless_asked(rpp_trainer, mock_get_model, mock_dataset, mock_tokenizer, reward_args):
    """It was hardcoded to True for both models."""
    result = runner.invoke(app, [*RPP, *reward_args])
    assert result.exit_code == 0, result.output
    assert all(kw["trust_remote_code"] is False for kw in _types_and_kwargs(mock_get_model).values())

    mock_get_model.reset_mock()
    result = runner.invoke(app, [*RPP, *reward_args, "--trust-remote-code"])
    assert result.exit_code == 0, result.output
    assert all(kw["trust_remote_code"] is True for kw in _types_and_kwargs(mock_get_model).values())


def test_merge_exposes_trust_remote_code():
    result = runner.invoke(app, ["merge", "--help"], env={"COLUMNS": "300"})

    assert "--Trust-remote-code" in result.output


# reinforce-pp checks ------------------------------------------------------------------


def test_reinforce_pp_missing_ref_model_fails_before_loading_anything(rpp_trainer, mock_get_model, mock_dataset, mock_tokenizer, reward_args):
    """Checked after the policy had loaded, and raised as typer.Exit(<message>)."""
    result = runner.invoke(app, ["reinforce-pp", "--model", "gpt2", "--dataset", "fake_dataset", *reward_args])

    assert result.exit_code == 1
    assert "--ref-model" in result.output
    mock_get_model.assert_not_called()


def test_reinforce_pp_zero_steps_is_an_error(rpp_trainer, mock_get_model, mock_dataset, mock_tokenizer, reward_args):
    """Fewer prompts than one batch trained for zero steps and reported success."""
    mock_dataset.return_value.__len__.return_value = 3

    result = runner.invoke(app, [*RPP, *reward_args, "--batch-size", "4"])

    assert result.exit_code == 1
    assert "0 training steps" in result.output
    rpp_trainer.return_value.train.assert_not_called()


# grpo ----------------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["yes", "maybe", "ture"])
def test_grpo_use_vllm_rejects_what_it_cannot_parse(value, grpo_trainer, mock_get_model, mock_dataset, mock_tokenizer, reward_args):
    """Anything but 'true' used to mean false: `--use-vllm yes` generated locally."""
    result = runner.invoke(app, [*GRPO, *reward_args, "--use-vllm", value])

    if value == "yes":
        assert result.exit_code == 0, result.output
        assert grpo_trainer.call_args.kwargs["use_vllm"] is True
    else:
        assert result.exit_code == 1
        assert "--use-vllm takes true or false" in result.output
        mock_get_model.assert_not_called()


@pytest.mark.parametrize(("value", "expected"), [("true", True), ("True", True), ("1", True), ("false", False), ("0", False)])
def test_grpo_use_vllm_values(value, expected, grpo_trainer, mock_get_model, mock_dataset, mock_tokenizer, reward_args):
    result = runner.invoke(app, [*GRPO, *reward_args, "--use-vllm", value])

    assert result.exit_code == 0, result.output
    assert grpo_trainer.call_args.kwargs["use_vllm"] is expected


def test_grpo_defaults_fit_one_gpu_and_add_no_system_prompt(grpo_trainer, mock_get_model, mock_dataset, mock_tokenizer, reward_args):
    """G=64 at batch 4 sampled 256 completions a step; every dataset got a math prompt."""
    result = runner.invoke(app, [*GRPO, *reward_args])

    assert result.exit_code == 0, result.output
    assert grpo_trainer.call_args.kwargs["config"].group_size == 8
    assert grpo_trainer.call_args.kwargs["generation_config"].num_return_sequences == 8
    assert mock_dataset.call_args.kwargs["system_prompt"] is None


def test_grpo_math_system_prompt_is_a_preset(grpo_trainer, mock_get_model, mock_dataset, mock_tokenizer, reward_args):
    result = runner.invoke(app, [*GRPO, *reward_args, "--system-prompt", "math"])

    assert result.exit_code == 0, result.output
    assert mock_dataset.call_args.kwargs["system_prompt"] == SYSTEM_PROMPT_PRESETS["math"]
    assert "<answer></answer>" in SYSTEM_PROMPT_PRESETS["math"]


def test_grpo_custom_system_prompt_is_used_verbatim(grpo_trainer, mock_get_model, mock_dataset, mock_tokenizer, reward_args):
    result = runner.invoke(app, [*GRPO, *reward_args, "--system-prompt", "Be brief."])

    assert result.exit_code == 0, result.output
    assert mock_dataset.call_args.kwargs["system_prompt"] == "Be brief."
