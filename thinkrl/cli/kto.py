import os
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

from thinkrl.cli.options import (
    LORA_INIT_HELP,
    PRECISION_HELP,
    TRUST_REMOTE_CODE_HELP,
    UmbrellaHelpCommand,
    resolve_precision,
)
from thinkrl.cli.rewards import REMOTE_RM_HELP, REWARD_FN_HELP, build_reward


app = typer.Typer(
    name="kto",
    help="ThinkRL KTO (Kahneman-Tversky Optimization) Command",
    add_completion=False,
    rich_markup_mode="rich",
)


@app.command(name="kto", cls=UmbrellaHelpCommand)
def kto_cmd(
    model: Annotated[str, Option("--model", "-m", help="Model name or path")],
    dataset: Annotated[str, Option("--dataset", "-d", help="Prompt dataset name or path")],
    dataset_split: Annotated[str, Option("--dataset-split", help="Dataset split to load")] = "train",
    dataset_config: Annotated[
        str | None, Option("--dataset-config", help="Dataset config name (e.g., 'main' for gsm8k)")
    ] = None,
    prompt_column: Annotated[str, Option("--prompt-column", "-pc", help="Column name for prompts")] = "prompt",
    source: Annotated[
        str, Option("--source", "-s", help="Dataset source: 'hf' (HuggingFace), 'local', 'json', 'csv'")
    ] = "hf",
    output_dir: Annotated[Path, Option("--output-dir", "-o", help="Output directory")] = Path("./kto_output"),
    learning_rate: Annotated[float, Option("--learning-rate", "--lr", help="Learning rate")] = 1e-6,
    beta: Annotated[float, Option("--beta", help="KTO Beta coefficient")] = 0.1,
    lambda_d: Annotated[float, Option("--lambda-d", help="Weight for desirable generations")] = 1.0,
    lambda_u: Annotated[float, Option("--lambda-u", help="Weight for undesirable generations")] = 1.0,
    reward_threshold: Annotated[float, Option("--reward-threshold", help="Threshold to binarize rewards")] = 0.5,
    entropy_coef: Annotated[float, Option("--entropy-coef", help="Entropy regularization coefficient")] = 0.0,
    batch_size: Annotated[int, Option("--batch-size", help="Batch size")] = 4,
    steps: Annotated[int, Option("--steps", help="Number of training steps")] = 1000,
    n_epochs: Annotated[int, Option("--n-epochs", help="Number of epochs per rollout")] = 1,
    lora_r: Annotated[int | None, Option("--lora-r", help="LoRA rank (enables LoRA if set)")] = None,
    trust_remote_code: Annotated[
        bool, Option("--trust-remote-code/--no-trust-remote-code", help=TRUST_REMOTE_CODE_HELP)
    ] = False,
    lora_init: Annotated[
        str, Option("--lora-init", help=LORA_INIT_HELP)
    ] = "default",
    precision: Annotated[str | None, Option("--precision", help=PRECISION_HELP)] = None,
    bf16: Annotated[bool | None, Option("--bf16/--no-bf16", hidden=True)] = None,
    fp16: Annotated[bool | None, Option("--fp16/--no-fp16", hidden=True)] = None,
    flash_attention: Annotated[
        bool, Option(
            "--flash-attn/--no-flash-attn",
            "--flash-attention/--no-flash-attention",
            help="Use Flash Attention 2 (falls back to the default attention if flash-attn is not installed)",
        )
    ] = False,
    use_vllm: Annotated[bool, Option("--use-vllm/--no-use-vllm", "--vllm/--no-vllm", help="Use vLLM for generation")] = False,
    reward_fn: Annotated[str | None, Option("--reward-fn", help=REWARD_FN_HELP)] = None,
    remote_rm_url: Annotated[str | None, Option("--remote-rm-url", help=REMOTE_RM_HELP)] = None,
    target_column: Annotated[str, Option("--target-column", help="Column name for target answers")] = "answer",
    dry_run: Annotated[bool, Option("--dry-run", help="Initialize and validate, but do not train")] = False,
):
    """
    Kahneman-Tversky Optimization (KTO).

    Online version of KTO that uses a reward function to binarize generated
    completions into desirable and undesirable sets, then optimizes using
    the KTO loss function.

    Example:
        thinkrl kto --model meta-llama/Llama-3.1-8B --dataset gsm8k --beta 0.1
    """
    if reward_fn and remote_rm_url:
        typer.echo("Error: --reward-fn and --remote-rm-url were both given. Pass at most one.", err=True)
        raise typer.Exit(1)

    resolved_precision, use_bf16, use_fp16 = resolve_precision(precision=precision, bf16=bf16, fp16=fp16)

    typer.echo("=" * 60)
    typer.echo("ThinkRL KTO (Kahneman-Tversky Optimization)")
    typer.echo("=" * 60)
    typer.echo(f"Model: {model}")
    typer.echo(f"Dataset: {dataset}")
    typer.echo(f"Output: {output_dir}")
    typer.echo(f"Beta: {beta}")
    typer.echo(f"Steps: {steps}")
    typer.echo(f"Precision: {resolved_precision}")
    typer.echo()

    if reward_fn or remote_rm_url:
        reward_func_callable = build_reward(reward_fn, remote_rm_url)
    else:
        typer.echo("Warning: No reward function provided. Using dummy equality-based reward.")

        def reward_func_callable(prompts, completions, targets=None, **kwargs):
            if not targets:
                return torch.zeros(len(completions))
            return torch.tensor([1.0 if t.strip() in c else 0.0 for c, t in zip(completions, targets)])

    from thinkrl.algorithms.kto import KTOConfig
    from thinkrl.data.datasets import RLHFDataset
    from thinkrl.models.loader import get_model
    from thinkrl.training.kto_trainer import KTOTrainer
    from thinkrl.utils.distributed_util import get_local_rank, init_distributed

    init_distributed()
    local_rank = get_local_rank()

    typer.echo("Loading models...")
    policy_model = get_model(
        model,
        model_type="actor",
        bf16=use_bf16,
        fp16=use_fp16,
        use_flash_attention=flash_attention,
        trust_remote_code=trust_remote_code,
        lora_rank=lora_r if lora_r else 0,
        lora_init_type=lora_init,
        device_map={"": local_rank} if torch.cuda.is_available() else None,
    )

    ref_model = get_model(
        model,
        model_type="ref",
        bf16=use_bf16,
        fp16=use_fp16,
        use_flash_attention=flash_attention,
        trust_remote_code=trust_remote_code,
        lora_rank=0,
        device_map={"": local_rank} if torch.cuda.is_available() else None,
    )

    tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left", trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    typer.echo(f"Loading dataset: {dataset}")
    train_dataset = RLHFDataset(
        dataset_name_or_path=dataset,
        tokenizer=tokenizer,
        split=dataset_split,
        prompt_column=prompt_column,
        source=source,
        target_column=target_column,
        dataset_config=dataset_config,
    )

    config = KTOConfig(
        learning_rate=learning_rate,
        beta=beta,
        lambda_d=lambda_d,
        lambda_u=lambda_u,
        n_epochs=n_epochs,
        use_vllm=use_vllm,
        entropy_coef=entropy_coef,
    )

    trainer = KTOTrainer(
        model=policy_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=train_dataset,
        reward_fn=reward_func_callable,
        config=config,
        use_vllm=use_vllm,
        reward_threshold=reward_threshold,
        precision=resolved_precision,
    )

    if dry_run:
        typer.echo("Dry run: exiting before training.")
        raise typer.Exit(0)

    typer.echo("Starting KTO loop...")
    trainer.train(steps=steps, batch_size=batch_size)

    typer.echo("Training complete.")

    # Save model
    if output_dir and local_rank == 0:
        from thinkrl.models.actor import Actor

        os.makedirs(output_dir, exist_ok=True)
        cast(Actor, policy_model).save_pretrained(str(output_dir))
        tokenizer.save_pretrained(output_dir)
        typer.echo(f"Model saved to {output_dir}")


def main():
    app()


if __name__ == "__main__":
    main()
