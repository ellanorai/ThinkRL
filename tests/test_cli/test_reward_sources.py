"""Every RL command needs exactly one reward source, checked before any model loads.

grpo and reinforce-pp used to fall back to a reward equal to the completion's character
length; dapo, dr-grpo, ppo and vapo still did, and prime to a length threshold, and dapo,
dr-grpo and prime had no way to pass a real reward at all. Each announced the placeholder
with one warning line and trained the model to write more. grpo also let --remote-rm-url
silently override --reward-fn.
"""

from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from thinkrl.cli.main import app


runner = CliRunner()

# command -> (arguments every invocation needs, the trainer class to stub)
COMMANDS = {
    "grpo": (["--ref-model", "gpt2"], "thinkrl.training.grpo_trainer.GRPOTrainer"),
    "reinforce-pp": (["--ref-model", "gpt2"], "thinkrl.training.reinforce_pp_trainer.ReinforcePPTrainer"),
    "dapo": ([], "thinkrl.training.dapo_trainer.DAPOTrainer"),
    "dr-grpo": ([], "thinkrl.training.dr_grpo_trainer.DrGRPOTrainer"),
    "prime": ([], "thinkrl.training.prime_trainer.PRIMETrainer"),
    "ppo": ([], "thinkrl.training.ppo_trainer.PPOTrainer"),
    "vapo": ([], "thinkrl.training.vapo_trainer.VAPOTrainer"),
}
# The commands that gained --reward-fn, --remote-rm-url and --target-column here.
NEW_REWARD_FLAGS = ["dapo", "dr-grpo", "prime", "ppo", "vapo"]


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


def _invoke(command, *extra):
    base, _ = COMMANDS[command]
    return runner.invoke(app, [command, "--model", "gpt2", "--dataset", "fake_dataset", *base, *extra])


@pytest.mark.parametrize("command", list(COMMANDS))
def test_no_reward_is_an_error_before_any_model_loads(command, mock_get_model, mock_dataset, mock_tokenizer):
    with patch(COMMANDS[command][1]) as trainer:
        result = _invoke(command)

    assert result.exit_code == 1
    assert "no reward" in result.output
    assert "--reward-fn" in result.output
    mock_get_model.assert_not_called()
    trainer.assert_not_called()


@pytest.mark.parametrize("command", list(COMMANDS))
def test_two_reward_sources_are_refused(command, mock_get_model, mock_dataset, mock_tokenizer, reward_args):
    with patch(COMMANDS[command][1]) as trainer:
        result = _invoke(command, *reward_args, "--remote-rm-url", "http://localhost:5000")

    assert result.exit_code == 1
    assert "exactly one reward source" in result.output
    mock_get_model.assert_not_called()
    trainer.assert_not_called()


@pytest.mark.parametrize("command", ["ppo", "vapo"])
def test_reward_model_and_reward_fn_together_are_refused(command, mock_get_model, mock_dataset, mock_tokenizer, reward_args):
    with patch(COMMANDS[command][1]):
        result = _invoke(command, *reward_args, "--reward-model", "some/reward-model")

    assert result.exit_code == 1
    assert "exactly one reward source" in result.output
    mock_get_model.assert_not_called()


@pytest.mark.parametrize("command", list(COMMANDS))
def test_reward_fn_reaches_the_trainer(command, mock_get_model, mock_dataset, mock_tokenizer, reward_args):
    with patch(COMMANDS[command][1]) as trainer:
        result = _invoke(command, *reward_args)

    assert result.exit_code == 0, result.output
    reward = trainer.call_args.kwargs["reward_fn"]
    assert reward.__module__ == "reward_module" and reward.__name__ == "reward_fn"
    assert reward(["p", "p"], ["a", "b"]).tolist() == [0.0, 0.0]


@pytest.mark.parametrize("command", list(COMMANDS))
def test_remote_rm_url_reaches_the_trainer(command, mock_get_model, mock_dataset, mock_tokenizer):
    with patch(COMMANDS[command][1]) as trainer, patch("thinkrl.rewards.RemoteRewardScorer") as scorer:
        result = _invoke(command, "--remote-rm-url", "http://localhost:5000")

    assert result.exit_code == 0, result.output
    scorer.assert_called_once_with(remote_urls="http://localhost:5000")
    assert trainer.call_args.kwargs["reward_fn"] is scorer.return_value


@pytest.mark.parametrize("command", NEW_REWARD_FLAGS)
def test_target_column_reaches_the_dataset(command, mock_get_model, mock_dataset, mock_tokenizer, reward_args):
    """Without it a reward function never saw the reference answers."""
    with patch(COMMANDS[command][1]):
        result = _invoke(command, *reward_args, "--target-column", "solution")

    assert result.exit_code == 0, result.output
    assert mock_dataset.call_args.kwargs["target_column"] == "solution"


@pytest.mark.parametrize("command", ["grpo", "dapo"])
def test_unloadable_reward_fn_is_an_error(command, mock_get_model, mock_dataset, mock_tokenizer, tmp_path):
    with patch(COMMANDS[command][1]) as trainer:
        result = _invoke(command, "--reward-fn", f"{tmp_path / 'missing.py'}:reward_fn")

    assert result.exit_code == 1
    assert "Error loading reward function" in result.output
    trainer.assert_not_called()
