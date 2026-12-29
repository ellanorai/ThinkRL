"""Exercise all training commands without mocks or external downloads."""

import json
from pathlib import Path
import runpy
import sys

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
import torch
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from typer.testing import CliRunner

from thinkrl.cli.main import app


COMMANDS = "rloo orpo reinforce grpo dr-grpo dapo gspo papo prime ppo vapo kto star reinforce-pp ipo dpo copo".split()
EXAMPLES = "example_kto example_grpo example_reinforce_pp example_star".split()


@pytest.mark.parametrize(
    "command,via_yaml",
    [(name, False) for name in COMMANDS + EXAMPLES] + [(name, True) for name in COMMANDS],
)
def test_command_changes_checkpoint(command, tmp_path, monkeypatch, via_yaml):
    model_dir = tmp_path / "base"
    output = tmp_path / command
    torch.manual_seed(5)
    model = GPT2LMHeadModel(
        GPT2Config(
            n_layer=1,
            n_head=1,
            n_embd=16,
            vocab_size=32,
            n_positions=128,
            eos_token_id=1,
            pad_token_id=0,
            bos_token_id=1,
        )
    )
    model.save_pretrained(model_dir)
    backend = Tokenizer(models.WordLevel({f"w{i}": i for i in range(32)}, unk_token="w1"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="w0", eos_token="w1", model_max_length=64)
    tok.save_pretrained(model_dir)
    dataset = tmp_path / "examples.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps({"prompt": f"w{i} w3 ", "chosen": "w4", "rejected": "w5", "answer": "w6"}) for i in (2, 7)
        )
    )
    if command.startswith("example_"):
        name = command.removeprefix("example_")
        script = Path(__file__).resolve().parents[2] / "examples" / "reasoning" / f"train_{name}.py"
        reward_file = tmp_path / "score.py"
        reward_file.write_text(
            "def reward_fn(prompts, completions, targets):\n    return [int(i%2==0) for i in range(len(prompts))]"
        )
        args = [
            command,
            "--model_name_or_path",
            str(model_dir),
            "--dataset_name",
            str(dataset),
            "--output_dir",
            str(output),
            "--reward_file",
            str(reward_file),
            "--max_new_tokens",
            "4",
            "--learning_rate",
            "0.001",
        ]
        if name in ("grpo", "reinforce_pp"):
            args += ["--ref_model_name_or_path", str(model_dir), "--group_size", "2"]
        if name == "star":
            args += ["--max_iterations", "1", "--base_steps", "1", "--warmup_steps", "0"]
        else:
            args += ["--max_steps", "1", "--batch_size", "2"]
        monkeypatch.setattr(sys, "argv", args)
        runpy.run_path(str(script), run_name="__main__")
    else:
        run_command(command, model, model_dir, dataset, output, tmp_path, tok, via_yaml)
    trained = GPT2LMHeadModel.from_pretrained(output)
    assert all(torch.isfinite(p).all() for p in trained.parameters())
    assert not torch.equal(model.transformer.wte.weight, trained.transformer.wte.weight)


def run_command(command, model, model_dir, dataset, output, tmp_path, tok, via_yaml):
    args = [
        command,
        "--model",
        str(model_dir),
        "--dataset",
        str(dataset),
        "--output-dir",
        str(output),
        "--learning-rate",
        "0.001",
    ]
    if command not in ("rloo", "orpo", "reinforce"):
        args += ["--no-bf16", "--source", "json"]
        if command != "star":
            args += ["--batch-size", "2"]
    if command in ("grpo", "reinforce-pp", "papo"):
        args += ["--ref-model", str(model_dir)]
    if command in ("grpo", "dr-grpo", "gspo", "papo", "dapo", "reinforce-pp"):
        args += ["--group-size", "2"]
    if command in ("star", "grpo"):
        args += ["--no-chat-template"]
    if command in ("star", "kto"):
        args += ["--no-flash-attention"]
    if command == "star":
        args += ["--max-iterations", "1", "--base-steps", "1", "--warmup-steps", "0"]
    if command == "prime":
        args += ["--num-generations-per-prompt", "2"]
    if command == "copo":
        from thinkrl.models.reward_model import RewardModel

        rm_dir = tmp_path / "rm"
        RewardModel(model.transformer).save_pretrained(str(rm_dir))
        tok.save_pretrained(rm_dir)
        args += [
            "--reward-model",
            str(rm_dir),
            "--iterations",
            "1",
            "--prompts-per-iteration",
            "2",
            "--num-generations",
            "2",
        ]
    if command in ("orpo", "dpo"):
        args += ["--grad-accum", "3"]
    if command == "dpo":
        args += ["--loss-type", "hinge"]
    if command not in ("dpo", "ipo", "orpo"):
        args += ["--max-new-tokens", "4"]
        if command != "copo":
            callback = tmp_path / "score.py"
            callback.write_text(
                "def reward_fn(prompts, completions, targets):\n    assert all(t=='w6' for t in targets)\n    return [int(i%2==0) for i in range(len(prompts))]"
            )
            args += ["--reward-fn", str(callback)]
        if command in ("rloo", "reinforce", "kto"):
            args += ["--steps", "1"]
    if via_yaml:
        options = {}
        extra = iter(args[9:])
        for key in extra:
            if key.startswith("--no-"):
                options[key[5:]] = False
            else:
                options[key[2:]] = next(extra)
        path = tmp_path / "train.json"
        path.write_text(
            json.dumps(
                {
                    "model": {"name_or_path": str(model_dir)},
                    "algorithm": {"name": command, "learning_rate": 0.001},
                    "data": {"dataset": str(dataset)},
                    "logging": {"output_dir": str(output)},
                    "cli": options,
                }
            )
        )
        args = ["train", "--config", str(path)]
    result = CliRunner().invoke(app, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
