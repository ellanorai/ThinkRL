from pathlib import Path
import sys
from typing import Annotated, cast

import torch
from transformers import AutoTokenizer


try:
    import typer
    from typer import Option
except ImportError:
    sys.exit("Error: typer is required for CLI. Install with: pip install typer")


app = typer.Typer(
    name="dapo",
    help="ThinkRL DAPO Training Command",
    add_completion=False,
    rich_markup_mode="rich",
)


@app.command(name="dapo")
def dapo(
    model: Annotated[str, Option("--model", "-m", help="Policy model name or path")],
    dataset: Annotated[str, Option("--dataset", "-d", help="Prompt dataset name or path")],
    ref_model: Annotated[
        str | None, Option("--ref-model", "-r", help="Reference model name or path. Only used if --kl-coeff > 0")
    ] = None,
    reward_path: Annotated[
        Path | None, Option("--reward-fn", exists=True, dir_okay=False, help="Trusted Python file defining reward_fn")
    ] = None,
    target_column: Annotated[str, Option("--target-column", help="Reference answer column for reward_fn")] = "answer",
    dataset_split: Annotated[str, Option("--dataset-split", help="Dataset split to load")] = "train",
    dataset_config: Annotated[str | None, Option("--dataset-config", help="Dataset config name")] = None,
    prompt_column: Annotated[str, Option("--prompt-column", "-pc", help="Column name for prompts")] = "prompt",
    source: Annotated[
        str, Option("--source", "-s", help="Dataset source: 'hf' (HuggingFace), 'local', 'json', 'csv'")
    ] = "hf",
    output_dir: Annotated[Path, Option("--output-dir", "-o", help="Output directory")] = Path("./dapo_output"),
    learning_rate: Annotated[float, Option("--learning-rate", "--lr", help="Learning rate")] = 1e-6,
    kl_coeff: Annotated[float, Option("--kl-coeff", help="KL penalty coefficient (0 disables it, per DAPO)")] = 0.0,
    epsilon_low: Annotated[float, Option("--epsilon-low", help="Lower clip range")] = 0.2,
    epsilon_high: Annotated[float, Option("--epsilon-high", help="Upper clip range (Clip-Higher)")] = 0.28,
    group_size: Annotated[int, Option("--group-size", "-g", help="Completions sampled per prompt")] = 16,
    epochs: Annotated[int, Option("--epochs", "--num-train-epochs", min=1, help="Dataset passes")] = 1,
    update_epochs: Annotated[int, Option("--update-epochs", min=1, help="DAPO epochs per rollout")] = 1,
    per_device_train_batch_size: Annotated[int, Option("--batch-size", "-b", help="Prompts per rollout")] = 4,
    lora_r: Annotated[int, Option("--lora-r", min=0, help="Policy LoRA rank (0 disables LoRA)")] = 0,
    max_new_tokens: Annotated[int, Option("--max-new-tokens", help="Generation budget per prompt")] = 256,
    bf16: Annotated[bool, Option("--bf16/--no-bf16", help="Use bfloat16 precision")] = True,
    trust_remote_code: Annotated[
        bool, Option("--trust-remote-code/--no-trust-remote-code", help="Allow executing custom model code")
    ] = False,
    max_length: Annotated[int, Option("--max-length", help="Maximum prompt length")] = 512,
    max_samples: Annotated[int | None, Option("--max-samples", help="Maximum number of samples to load")] = None,
    seed: Annotated[int, Option("--seed", help="Random seed for reproducibility")] = 42,
    dry_run: Annotated[bool, Option("--dry-run", help="Initialize and validate, but do not train")] = False,
):
    """
    Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO).

    Critic-free RL with asymmetric clipping and token-level loss, scored by a reward
    function.

    Example:
        thinkrl dapo --model gpt2 --dataset Anthropic/hh-rlhf --group-size 16
    """
    typer.echo("=" * 60)
    typer.echo("ThinkRL Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO)")
    typer.echo("=" * 60)
    typer.echo(f"Model: {model}")
    typer.echo(f"Ref Model: {ref_model if ref_model else 'none (KL disabled)' if kl_coeff == 0 else 'required'}")
    typer.echo(f"Dataset: {dataset}")
    typer.echo(f"Output: {output_dir}")
    typer.echo(f"Learning rate: {learning_rate}")
    typer.echo(f"Clip range: [{epsilon_low}, {epsilon_high}]")
    typer.echo(f"Group size: {group_size}")
    typer.echo(f"Epochs per rollout: {update_epochs}")
    typer.echo(f"Batch size: {per_device_train_batch_size}")
    typer.echo(f"BF16: {bf16}")
    typer.echo()

    if kl_coeff > 0 and not ref_model:
        typer.echo("Error: --kl-coeff > 0 requires a reference model (`--ref-model`).", err=True)
        raise typer.Exit(code=1)

    if kl_coeff != 0:
        raise typer.BadParameter("DAPO does not implement a KL penalty. Set --kl-coeff 0.")
    if max_new_tokens < 2:
        raise typer.BadParameter("DAPO needs at least two generation tokens.")

    from thinkrl.utils import set_seed

    set_seed(seed)

    from transformers import GenerationConfig

    from thinkrl.algorithms.dapo import DAPOConfig
    from thinkrl.data.datasets import RLHFDataset
    from thinkrl.models.loader import get_model
    from thinkrl.training.dapo_trainer import DAPOTrainer

    typer.echo("Loading models...")
    policy_model = get_model(
        model,
        model_type="actor",
        lora_rank=lora_r,
        bf16=bf16,
        trust_remote_code=trust_remote_code,
        use_flash_attention=False,
    )
    ref_model_inst = (
        get_model(
            ref_model, model_type="ref", bf16=bf16, trust_remote_code=trust_remote_code, use_flash_attention=False
        )
        if ref_model
        else None
    )

    tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    typer.echo(f"Loading dataset: {dataset} (source={source}, split={dataset_split})")
    train_dataset = RLHFDataset(
        dataset_name_or_path=dataset,
        tokenizer=tokenizer,
        split=dataset_split,
        prompt_column=prompt_column,
        target_column=target_column,
        source=source,
        max_length=max_length,
        max_samples=max_samples,
        dataset_config=dataset_config,
    )

    if reward_path is not None:
        from thinkrl.cli.reward_callback import load_reward_callback

        reward_fn = load_reward_callback(reward_path)
    else:
        typer.echo("Warning: Using a dummy length reward. Supply --reward-fn for training.")

        def reward_fn(prompts: list[str], completions: list[str], **_kwargs) -> torch.Tensor:
            return torch.tensor([float(len(c)) for c in completions])

    trainer = DAPOTrainer(
        model=policy_model,
        ref_model=ref_model_inst,
        tokenizer=tokenizer,
        dataset=train_dataset,
        reward_fn=reward_fn,
        config=DAPOConfig(
            learning_rate=learning_rate,
            beta=kl_coeff,
            max_len=max_new_tokens,
            cache_len=max(1, max_new_tokens // 4),
            epsilon_low=epsilon_low,
            epsilon_high=epsilon_high,
            group_size=group_size,
            n_epochs=update_epochs,
        ),
        generation_config=GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            num_return_sequences=group_size,
        ),
    )

    if dry_run:
        typer.echo("Dry run: exiting before training.")
        raise typer.Exit(0)

    typer.echo("Starting training loop...")
    dataset_len = len(train_dataset)
    total_steps = dataset_len // max(1, per_device_train_batch_size)
    if total_steps == 0:
        typer.echo(
            f"Error: {dataset_len} prompts at batch size {per_device_train_batch_size} gives 0 training steps.",
            err=True,
        )
        raise typer.Exit(code=1)
    trainer.train(steps=total_steps * epochs, batch_size=per_device_train_batch_size)

    typer.echo("Training complete.")

    from thinkrl.models.actor import Actor

    output_dir.mkdir(parents=True, exist_ok=True)
    cast(Actor, policy_model).save_pretrained(str(output_dir))
    tokenizer.save_pretrained(output_dir)
    typer.echo(f"Model saved to {output_dir}")


def main():
    app()


if __name__ == "__main__":
    main()
