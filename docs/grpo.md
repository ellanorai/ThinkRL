# GRPO Training Guide

Group Relative Policy Optimization, as described in
[DeepSeekMath](https://arxiv.org/abs/2402.03300), Appendix A.1.6.

GRPO removes the critic used by PPO. For each prompt it samples a group of `G` completions,
normalizes their rewards within the group to obtain advantages, and optimizes a PPO-style
clipped surrogate with a direct KL penalty against a frozen reference model.

> **Status**: the CLI trains end to end, but GRPO has not been validated against accuracy
> benchmarks. Treat results as unverified. REINFORCE++ is the validated algorithm.

## Quick Start

```bash
# Activate your environment
source .venv/bin/activate

# Basic training command
thinkrl grpo \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --ref-model Qwen/Qwen2.5-0.5B-Instruct \
    --dataset openai/gsm8k \
    --dataset-config main \
    --prompt-column question \
    --target-column answer \
    --group-size 8 \
    --batch-size 2 \
    --reward-fn my_reward.py:reward_fn
```

A reference model and a reward are required. GRPO's KL penalty is computed against the
reference model, and the command exits with an error if `--ref-model` is omitted, or
unless exactly one of `--reward-fn` and `--remote-rm-url` is given. The same rule holds for
`reinforce-pp`, `ppo`, `vapo` (which also accept `--reward-model`), `dapo`, `dr-grpo` and
`prime`, which used to fall back to a reward based on completion length.

## Installation

```bash
git clone https://github.com/ellanorai/ThinkRL.git
cd ThinkRL

python -m venv .venv
source .venv/bin/activate

pip install -e .
```

A CUDA GPU is required. The dependency set includes CUDA-only packages and the training
loop holds a policy model, a reference model, and a full group of rollouts at once.

## CLI Reference

`thinkrl grpo --help` lists the options under section headings, in this order: Core,
Model, Data, Grpo, Generation, Optimization, Memory, Vllm, Logging, Checkpointing,
Evaluation, Misc. The headings are only titles. Flags are shown
with a capital first letter (`--Model`), and any case works when typed: `--Model` and
`--model` are the same flag, so the commands below work as written.

### Required Arguments

| Flag | Description |
| --- | --- |
| `--model`, `-m` | Policy model name or path |
| `--ref-model`, `-r` | Reference model for the KL penalty |
| `--dataset`, `-d` | Prompt dataset name or path |

### Dataset Arguments

| Flag | Default | Description |
| --- | --- | --- |
| `--source`, `-s` | `hf` | One of `hf`, `local`, `json`, `csv` |
| `--dataset-split` | `train` | Split to load |
| `--dataset-config` | `None` | Config name, for example `main` for gsm8k |
| `--prompt-column`, `-pc` | `prompt` | Column holding the prompt |
| `--target-column` | `answer` | Column holding the reference answer |
| `--max-samples` | all | Cap on samples loaded |
| `--max-length` | `512` | Maximum prompt length in tokens |
| `--system-prompt` | none | Prepended to every prompt. `math` selects a preset asking for `<think>`/`<answer>` formatted solutions |

`--max-length` truncates the prompt only. Completion length is set by `--max-new-tokens`.

### Training Arguments

| Flag | Default | Description |
| --- | --- | --- |
| `--group-size`, `-g` | `8` | Completions sampled per prompt (`G`) |
| `--batch-size`, `-b` | `4` | Prompts per device per step |
| `--epochs` | `1` | Passes over the dataset |
| `--max-steps` | `None` | Stop after N training steps (overrides `--epochs`) |
| `--updates-per-rollout` | `1` | Optimisation passes over each batch of rollouts (`mu` in the paper) |
| `--max-new-tokens` | `256` | Generation budget per completion |
| `--learning-rate`, `--lr` | `1e-6` | Optimizer learning rate |
| `--clip-epsilon` | `0.2` | PPO clipping range |
| `--kl-coeff` | `0.04` | KL penalty coefficient (`beta`; `0` disables `--ref-model`) |

With `--updates-per-rollout 1` the policy that sampled a batch is the one being updated,
so the importance ratio is 1 and clipping never engages; above 1, later passes are
off-policy and the clipped ratio does its job. `--epochs` used to set both this and the
number of dataset passes.

Each step generates `batch_size * group_size` sequences: 32 with the defaults. The
default used to be `G = 64` (DeepSeekMath's value), 256 sequences per step, which does not
fit on a single consumer GPU; raise `--group-size` as memory allows.

`--system-prompt` used to default to a math preset, so every dataset, code and chat
included, was told to solve a math problem inside `<answer>` tags. Pass
`--system-prompt math` to get that preset.

The step count is `epochs * dataset_size // batch_size`. If that evaluates to zero the
command exits with an error rather than reporting a completed run.

### LoRA Arguments

| Flag | Default | Description |
| --- | --- | --- |
| `--lora-r` | `None` | LoRA rank; LoRA is enabled when set |
| `--lora-alpha` | `16` | LoRA alpha scaling |
| `--lora-init` | `default` | One of `default`, `gaussian`, `pissa`, `pissa_niter_[n]` (`garbage` was listed here and crashed) |
| `--load-in-4bit` | off | Load policy model in 4-bit (QLoRA) |

### Optimization Arguments

| Flag | Default | Description |
| --- | --- | --- |
| `--precision` | `auto` | One of `auto`, `bf16`, `fp16` (AMP + GradScaler), `fp32` (legacy `--bf16`/`--fp16` flags also accepted) |
| `--flash-attn` / `--no-flash-attn` | `--no-flash-attn` | Flash Attention 2 |
| `--gradient-checkpointing` | off | Trade compute for memory |

### Logging Arguments

| Flag | Default | Description |
| --- | --- | --- |
| `--logging-backend` | `tensorboard` | One of `tensorboard`, `wandb`, `none` |
| `--wandb-project` | `thinkrl-grpo` | W&B project name |
| `--output-dir`, `-o` | `./grpo_output` | Where the trained model is written |
| `--inspect-every` | `0` | Print sample prompts, completions and rewards every N steps |

With `--logging-backend tensorboard` (written to `OUTPUT_DIR/tensorboard`) or `wandb`, the
following are recorded each step: `train/loss`, `train/reward_mean`, `train/reward_std`,
`train/kl_mean`, `train/advantage_mean`, `train/clip_fraction`, `train/grad_norm`,
`train/epoch` and `train/rollout_reward_mean`, plus `eval/*` when evaluation is on.

A reward curve cannot tell a policy that is learning from a broken reward function or
empty completions. `--inspect-every` prints what is actually being scored.

### Checkpoint and Evaluation Arguments

| Flag | Default | Description |
| --- | --- | --- |
| `--save-every` | `0` | Write a checkpoint to `OUTPUT_DIR/checkpoints` every N steps |
| `--max-checkpoints` | `5` | Checkpoints kept before the oldest rotates out |
| `--eval-split` | `None` | Held-out split of the same dataset, for example `test` |
| `--eval-every` | `0` | Evaluate on `--eval-split` every N steps |
| `--eval-max-samples` | all | Cap on held-out samples |

The trained model is always written to `OUTPUT_DIR` at the end; `--save-every` adds
periodic checkpoints so a crash does not lose the run. Evaluation scores the held-out
split with the same reward function. Training reward is the quantity being optimised, so
it rises whether or not the policy improves; a held-out number that diverges from it is
what catches a policy that has learned the verifier rather than the task. With evaluation
on, the checkpoint manager ranks "best" by `eval/reward_mean`. `--eval-split` and
`--eval-every` must be given together.

### Advanced Arguments

| Flag | Default | Description |
| --- | --- | --- |
| `--use-vllm` | `false` | Use a vLLM server for generation: `true` or `false` (also `1`/`0`, `yes`/`no`, `on`/`off`). Any other value is an error; it used to mean false |
| `--vllm-url` | `http://localhost:8000` | Address of the worker started with `thinkrl-vllm-worker` |
| `--vllm-group-port` | `51216` | NCCL group port for weight synchronization |
| `--vllm-sync-world-size` | `2` | Processes in the weight sync: trainer ranks plus the server |
| `--remote-rm-url` | `None` | Score completions with a reward model server instead of `--reward-fn`. Passing both is an error |
| `--dry-run` | off | Build models, dataset and trainer, then exit before training |

See [the vLLM worker guide](./vllm_worker.md) for starting a worker.

## Reward Functions

### Using the Universal Reward

`UniversalReward` handles numerical equivalence for math, markdown block extraction for
code, normalized string matching for text, and `<think>...</think><answer>...</answer>`
structure validation. `examples/rewards/reward_config.py` is a ready-made configuration:

```bash
thinkrl grpo ... --system-prompt math --reward-fn examples/rewards/reward_config.py:reward_fn
```

It scores the `<think>`/`<answer>` format, which `--system-prompt math` asks for.

### Custom Reward Functions

```python
# my_reward.py
import torch

def reward_fn(prompts: list[str], completions: list[str], **kwargs) -> torch.Tensor:
    """
    Args:
        prompts: One entry per completion, repeated group_size times per prompt.
        completions: The generated text.
        **kwargs: Contains 'targets' when --target-column is set, aligned with completions.

    Returns:
        One reward per completion, in the same order as `completions`.
    """
    targets = kwargs.get("targets") or [None] * len(completions)
    rewards = [
        1.0 if target and target.strip() in completion else 0.0
        for completion, target in zip(completions, targets)
    ]
    return torch.tensor(rewards, dtype=torch.float)
```

The returned tensor must have exactly `batch_size * group_size` entries. A mismatch raises
a `ValueError` naming both counts.

A reward is required. Earlier versions fell back to a placeholder equal to the character
length of each completion when `--reward-fn` was omitted, which trained the model to
produce longer output while looking like a configured run.

### Zero-variance groups

Advantages are normalized within each group. When every completion for a prompt receives
the same reward the group's standard deviation is zero, its advantages are zero, and it
contributes no gradient. This is expected early in a run, and the trainer logs a warning
with the number of affected groups. Persistent warnings mean the reward function is not
discriminating between completions.

## Example Configurations

### Math (GSM8K), single 24 GB GPU

```bash
thinkrl grpo \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --ref-model Qwen/Qwen2.5-0.5B-Instruct \
    --dataset openai/gsm8k --dataset-config main \
    --prompt-column question --target-column answer \
    --group-size 8 --batch-size 2 --max-length 512 \
    --lora-r 16 --bf16 --gradient-checkpointing \
    --reward-fn my_reward.py:reward_fn \
    --logging-backend wandb
```

### Local JSONL

Each line needs a prompt field and, if the reward function uses targets, an answer field:

```json
{"prompt": "What is 12 plus 30?", "answer": "42"}
```

```bash
thinkrl grpo \
    --model ./my-model --ref-model ./my-model \
    --dataset ./data.jsonl --source json \
    --group-size 8 --batch-size 2 \
    --reward-fn my_reward.py:reward_fn
```

### Validating a configuration without training

```bash
thinkrl grpo ... --dry-run
```

Loads both models, the tokenizer, the dataset and the trainer, then exits. Use it to catch
argument and memory problems before committing to a run.
