"""Exercise the three training commands without mocks or external downloads."""

import json

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
import torch
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from typer.testing import CliRunner

from thinkrl.cli.main import app


@pytest.mark.parametrize("command", ["rloo", "orpo", "reinforce"])
def test_command_changes_checkpoint(command, tmp_path):
    model_dir = tmp_path / "base"
    output = tmp_path / command
    torch.manual_seed(5)
    model = GPT2LMHeadModel(
        GPT2Config(
            n_layer=1,
            n_head=1,
            n_embd=16,
            vocab_size=32,
            n_positions=64,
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
    dataset.write_text(json.dumps({"prompt": "w2 w3", "chosen": "w4", "rejected": "w5", "answer": "w6"}))
    args = [command, "-m", str(model_dir), "-d", str(dataset), "-o", str(output), "--lr", "0.001"]
    if command == "orpo":
        args += ["--grad-accum", "3"]
    else:
        callback = tmp_path / "score.py"
        callback.write_text("def reward_fn(prompts, completions, targets):\n    return list(range(1, len(prompts)+1))")
        args += ["--reward-fn", str(callback), "--steps", "1", "--max-new-tokens", "4"]
    result = CliRunner().invoke(app, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    trained = GPT2LMHeadModel.from_pretrained(output)
    assert torch.isfinite(trained.transformer.wte.weight).all()
    assert not torch.equal(model.transformer.wte.weight, trained.transformer.wte.weight)
