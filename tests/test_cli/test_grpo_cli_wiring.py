"""What the GRPO CLI hands the trainer, and what it refuses.

* No reward is an error. It used to train on the completion's character length.
* --epochs is passes over the data; --updates-per-rollout is mu. --epochs used to set both.
* --max-new-tokens, checkpoints, held-out evaluation and rollout inspection reach the
  trainer. The trainer supported all four and the CLI exposed none of them.
* The default TensorBoard backend gets the training metrics. The CLI built the logger,
  wrote the hyperparameters to it, and never passed it on.
"""

from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from thinkrl.cli.main import app


runner = CliRunner()


@pytest.fixture
def mocks(tmp_path):
    reward = tmp_path / "reward.py"
    reward.write_text("import torch\n\ndef reward_fn(prompts, completions, **kwargs):\n    return torch.zeros(len(completions))\n")
    with (
        patch("thinkrl.training.grpo_trainer.GRPOTrainer") as trainer,
        patch("thinkrl.models.loader.get_model"),
        patch("thinkrl.data.datasets.RLHFDataset") as dataset,
        patch("thinkrl.utils.distributed_util.init_distributed"),
        patch("thinkrl.utils.distributed_util.get_local_rank", return_value=0),
        patch("transformers.AutoTokenizer") as tokenizer,
        patch("thinkrl.logging.tensorboard.TensorBoardLogger") as tensorboard,
    ):
        dataset.return_value.__len__.return_value = 100
        tokenizer.from_pretrained.return_value.pad_token_id = 0
        tokenizer.from_pretrained.return_value.eos_token_id = 1
        yield {
            "trainer": trainer,
            "dataset": dataset,
            "tensorboard": tensorboard,
            "args": [
                "grpo",
                "--model",
                "gpt2",
                "--ref-model",
                "gpt2",
                "--dataset",
                "fake_dataset",
                "--output-dir",
                str(tmp_path / "out"),
                "--reward-fn",
                f"{reward}:reward_fn",
            ],
        }


def _train_kwargs(mocks):
    return mocks["trainer"].return_value.train.call_args.kwargs


def _config(mocks):
    return mocks["trainer"].call_args.kwargs["config"]


def test_no_reward_is_an_error_not_a_length_reward():
    result = runner.invoke(app, ["grpo", "--model", "gpt2", "--ref-model", "gpt2", "--dataset", "d"])

    assert result.exit_code == 1
    assert "--reward-fn" in result.output


def test_reinforce_pp_with_no_reward_is_an_error_too():
    result = runner.invoke(app, ["reinforce-pp", "--model", "gpt2", "--ref-model", "gpt2", "--dataset", "d"])

    assert result.exit_code == 1
    assert "--reward-fn" in result.output


def test_epochs_no_longer_sets_the_updates_per_rollout(mocks):
    result = runner.invoke(app, [*mocks["args"], "--epochs", "3"])

    assert result.exit_code == 0, result.output
    assert _config(mocks).n_epochs == 1
    assert _train_kwargs(mocks)["steps"] == 3 * 100 // 4


def test_updates_per_rollout_sets_mu(mocks):
    result = runner.invoke(app, [*mocks["args"], "--updates-per-rollout", "4"])

    assert result.exit_code == 0, result.output
    assert _config(mocks).n_epochs == 4


def test_max_new_tokens_and_group_size_reach_generation(mocks):
    result = runner.invoke(app, [*mocks["args"], "--max-new-tokens", "1024", "--group-size", "8"])

    assert result.exit_code == 0, result.output
    generation = mocks["trainer"].call_args.kwargs["generation_config"]
    assert generation.max_new_tokens == 1024
    assert generation.num_return_sequences == 8


def test_the_default_tensorboard_logger_receives_the_metrics(mocks):
    result = runner.invoke(app, mocks["args"])

    assert result.exit_code == 0, result.output
    logger = mocks["tensorboard"].return_value
    assert _train_kwargs(mocks)["metric_logger"] is logger
    logger.finish.assert_called_once()


def test_save_every_writes_checkpoints_under_the_output_dir(mocks):
    result = runner.invoke(app, [*mocks["args"], "--save-every", "50", "--max-checkpoints", "2"])

    assert result.exit_code == 0, result.output
    kwargs = _train_kwargs(mocks)
    assert kwargs["checkpoint_dir"].endswith("out/checkpoints")
    assert kwargs["save_every"] == 50
    assert kwargs["max_checkpoints"] == 2


def test_no_periodic_checkpoints_by_default(mocks):
    result = runner.invoke(app, mocks["args"])

    assert result.exit_code == 0, result.output
    assert _train_kwargs(mocks)["checkpoint_dir"] is None


def test_eval_split_and_eval_every_reach_the_trainer(mocks):
    result = runner.invoke(app, [*mocks["args"], "--eval-split", "test", "--eval-every", "25", "--eval-max-samples", "64"])

    assert result.exit_code == 0, result.output
    splits = [call.kwargs["split"] for call in mocks["dataset"].call_args_list]
    assert splits == ["train", "test"]
    assert mocks["dataset"].call_args_list[1].kwargs["max_samples"] == 64
    kwargs = _train_kwargs(mocks)
    assert kwargs["eval_every"] == 25
    assert kwargs["eval_dataset"] is mocks["dataset"].return_value


@pytest.mark.parametrize(
    "extra",
    [["--eval-every", "25"], ["--eval-split", "test"]],
    ids=["every-without-split", "split-without-every"],
)
def test_half_an_eval_configuration_is_refused(mocks, extra):
    """Either flag alone would be silently ignored: the evaluator only runs with both."""
    result = runner.invoke(app, [*mocks["args"], *extra])

    assert result.exit_code == 1
    mocks["trainer"].assert_not_called()


def test_inspect_every_reaches_the_trainer(mocks):
    result = runner.invoke(app, [*mocks["args"], "--inspect-every", "10"])

    assert result.exit_code == 0, result.output
    assert _train_kwargs(mocks)["inspect_every"] == 10
