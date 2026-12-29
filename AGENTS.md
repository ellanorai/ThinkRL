# ThinkRL agent guide

Use this guide to build a fine-tuning job for a user or to integrate ThinkRL into
a Python application. Start with the user's model, dataset schema, feedback source,
compute budget and desired output. A reward function, a preference pair and a trained
reward model supply different information. Choose the method before writing the loader.

## 1. Check the environment

From the repository root, use a virtual environment with Python 3.10 through 3.12.
Install a PyTorch build for the intended device. For the examples below, run

```sh
python -m pip install -e ".[transformers,peft]"
thinkrl --help
thinkrl dr-grpo --help
thinkrl orpo --help
```

Use a decoder-only model that works with `AutoModelForCausalLM` and its matching
tokenizer. A local model directory can replace a Hub ID. In Python on Windows, use
forward slashes or a raw string for the path. Pin the model and dataset
revisions for a comparison. If a command has no revision flag, use a local snapshot.
Check the context limit against the longest prompt plus the generation budget.
The examples use full weights and small inputs. Choose a smaller local model for CPU checks.

## 2. Select the training interface

Use `thinkrl <command> --help` to confirm the flags for the installed version.
Use `thinkrl train --config` with any of the 17 [templates](configs/algos/).
Set `data.dataset`. Set `cli.reward_fn` to a trusted Python file for online
reward callbacks. Use `cli.reward_model` for COPO. For PPO and VAPO, remove
`cli.reward_fn` if you select `cli.reward_model`. Options in `cli` take precedence.
All 17 commands accept `--lora-r`. Use `--epochs` for dataset passes and
`--update-epochs` for optimization passes on the same rollout where available.

| Commands | Training data and feedback | Implementation detail |
|---|---|---|
| `dpo`, `ipo`, `orpo` | Prompt and two ranked completions | DPO and IPO compare with a frozen reference. ORPO uses the policy alone. |
| `grpo`, `dr-grpo`, `gspo`, `dapo`, `papo` | Prompts and a scorer for generated answers | Keep each prompt's samples together. GRPO requires a reference. The PAPO example masks text. |
| `reinforce`, `rloo`, `reinforce-pp` | Prompts and scalar rewards | RLOO needs multiple samples. REINFORCE++ requires a reference and supports general and baseline modes. |
| `ppo`, `vapo` | Prompts and a reward function or trained reward model | Budget memory for the critic. The critic estimates returns. |
| `prime` | Prompts and binary outcomes | The process model learns from 0 or 1. Supply a trainable process model if overriding the default. |
| `copo` | Prompts and a trained reward model for the CLI | Python integrations can supply a response scorer. Verify that the reward head was trained. |
| `kto`, `star` | Prompts and targets or a custom verifier | Online KTO thresholds rewards. STaR filters rationales and can retry with an answer hint during training. |

The examples below use two distinct datasets. For a Hub dataset, replace the file path
with its ID and use `--source hf`. Check the split, subset and column options. Map
nested conversations to the expected fields first. Apply the model's chat template
once. Keep the target out of the generation prompt and keep test rows out of training.

## 3. Write a custom verifier and run the CLI

Save these two training rows in `questions.jsonl`. Each line is one JSON object.

```jsonl
{"question":"What is 6 times 7? End with #### and the number.","gold":"42"}
{"question":"What is 8 minus 11? End with #### and the number.","gold":"-3"}
```

Save the following as `score.py`. It accepts a bare integer or a final line
with the requested marker. A correct formatted answer earns 2, another correct
answer earns 1 and a wrong answer earns 0. Adapt the parser to the actual task.
For PRIME, return binary correctness instead. Load only trusted reward files
because the CLI executes Python code from the file.

```python
import re
import torch


def reward_fn(prompts, completions, targets=None, **kwargs):
    if targets is None or len(prompts) != len(completions):
        raise ValueError("Expected one target and prompt per completion")
    scores = []
    for text, target in zip(completions, targets, strict=True):
        gold = str(target).strip()
        if not re.fullmatch(r"[+-]?\d+", gold):
            raise ValueError("Expected an integer target")
        last = text.strip().split("\n")[-1].strip()
        match = re.fullmatch(r"(####\s*)?([+-]?\d+)", last)
        correct = match is not None and int(match[2]) == int(gold)
        scores.append(2 if correct and match[1] else int(correct))
    return torch.tensor(scores, dtype=torch.float32)
```

Test the scorer before loading a model. Check partial numbers, wrong formatted
answers and empty completions. The trainer expands prompts and targets into
completion order. Return one finite score per completion in that same order.

```python
from score import reward_fn

assert reward_fn(["q"] * 5, ["#### 42", "42", "142", "#### 7", ""],
                 targets=["42"] * 5).tolist() == [2, 1, 0, 0, 0]
```

Run one small Dr. GRPO job. Use a fresh output directory for each experiment.

```sh
thinkrl dr-grpo --model Qwen/Qwen2.5-0.5B-Instruct --dataset questions.jsonl --source json --prompt-column question --target-column gold --reward-fn score.py --group-size 2 --batch-size 2 --max-new-tokens 32 --kl-coeff 0 --no-bf16 --output-dir outputs/math-check
```

Two questions only test the integration. If all answers in a group receive the
same reward, its relative advantage is zero. Check the decoded answers, parser,
sampling and group diversity. A KL or entropy term can still move the weights.

## 4. Write a Python trainer with custom data and settings

Use this route to change preprocessing, the optimizer or the training loop.
Save the following as `pairs.jsonl`. The chosen and rejected fields contain only
the candidate completions. Both use the same prompt.

```jsonl
{"request":"Capital of France?","preferred":"Paris","other":"Rome"}
{"request":"Capital of Japan?","preferred":"Tokyo","other":"Osaka"}
```

Save the next block as `train_pairs.py` and run `python train_pairs.py`.
This example uses ORPO with a custom optimizer. It checks the last loss, saves
the model and tokenizer, and reloads the checkpoint for an inference check.

```python
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from thinkrl.algorithms.orpo import ORPOConfig
from thinkrl.data.datasets import PreferenceDataset
from thinkrl.training.orpo_trainer import ORPOTrainer

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
out = Path("outputs/orpo-check")
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(model_id)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
data = PreferenceDataset(
    "pairs.jsonl", tokenizer=tok, source="json", split="train",
    prompt_column="request", chosen_column="preferred", rejected_column="other",
    max_length=128,
)
if len(data) != 2:
    raise ValueError("Expected two valid pairs in this example")

model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
cfg = ORPOConfig(learning_rate=1e-5, beta=0.1, batch_size=2, n_epochs=1)
optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=0)
trainer = ORPOTrainer(model=model, tokenizer=tok, train_dataset=data,
                      config=cfg, optimizer=optimizer, device=device)
metrics = trainer.train()
assert torch.isfinite(torch.tensor(metrics["loss"])).item()
out.mkdir(parents=True, exist_ok=False)
trainer.save_model(str(out))
del trainer, optimizer, model

tok = AutoTokenizer.from_pretrained(out)
saved = AutoModelForCausalLM.from_pretrained(out).eval()
with torch.no_grad():
    logits = saved(tok("Capital of France?", return_tensors="pt").input_ids).logits
    assert torch.isfinite(logits).all()
```

For a larger dataset, replace the two-row assertion with a validation of your
expected row count. Inspect a tokenized pair. The prompt and padding must have
labels of `-100` after collation. Ensure truncation leaves a distinct, predictable
completion on each side. Keep the first generated EOS when padding uses the same ID.

## 5. Customize the loop

- Start with the matching [CLI implementation](thinkrl/cli/) to see how to
  construct its [trainer](thinkrl/training/) and [algorithm](thinkrl/algorithms/).
  CLI names use hyphens. Python modules use underscores. REINFORCE++ is registered
  in [main.py](thinkrl/cli/main.py). Constructors vary across methods.
- For an online example, follow [DrGRPOTrainer](thinkrl/training/dr_grpo_trainer.py).
  Pass `model`, `tokenizer`, `dataset`, `reward_fn` and `config`.
  Build the dataset with [RLHFDataset](thinkrl/data/datasets.py). Call
  `trainer.train(steps=..., batch_size=...)`. Set the number of returned sequences
  to the group size. Keep any reference frozen and separate from the policy.
- For an application that already generates rollouts, see
  [DrGRPOAlgorithm.train_on_rollout](thinkrl/algorithms/dr_grpo.py). Pass
  `input_ids`, `attention_mask` and `labels` shaped [batch, sequence] and
  `rewards` shaped [batch]. Keep groups contiguous. Supply token-aligned
  `old_log_probs` if the sampling policy has changed since generation.
  This method performs optimization internally. Avoid a second optimizer step.
- For a custom preference loop, use [ORPOAlgorithm](thinkrl/algorithms/orpo.py).
  Get collated batches from `trainer.get_train_dataloader()`, move all tensors
  to the policy device and call `trainer.algorithm.training_step(batch)` in
  place of `trainer.train()`. Call `trainer.algorithm.update.flush()` at the end
  for a partial accumulation group. Use `compute_loss(batch)["loss"]` if your own
  loop manages backward, clipping and stepping.
- Check `--help` for LoRA support. For an adapter checkpoint, load the original
  base revision and attach the adapter with `PeftModel.from_pretrained(base, path)`.
  Save the tokenizer alongside the adapter. Verify reload on a fixed prompt.

## 6. Validate the result

For CPU checks, use a local model and hide CUDA before starting Python.
The [CLI tests](tests/test_cli/test_preference_commands.py) create a local model
and exercise all 17 commands plus the four [reasoning scripts](examples/reasoning/).
With the test dependencies installed, run

```sh
python -m pytest -o addopts= -q tests/test_cli/test_preference_commands.py tests/test_training/test_algorithm_readiness.py
```

Check finite gradients, optimizer steps and a nonzero change in trainable parameters
on a batch with a known learning signal. Compare base and trained answers on the
same held-out rows with identical decoding settings. Record the commit, seed,
model revision, data split, reward definition, settings, metrics and checkpoint path.
A successful update alone cannot show an accuracy gain. See the
[benchmark instructions](examples/colab/README.md) and
[paired results](examples/colab/RTX4060_RESULTS.md).
