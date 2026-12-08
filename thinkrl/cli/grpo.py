import os
from pathlib import Path
import sys
from typing import Annotated

import torch
from transformers import AutoTokenizer, GenerationConfig


try:
    import typer
    from typer import Option
except ImportError:
    sys.exit("Error: typer is required for CLI. Install with: pip install typer")

from thinkrl.cli.options import (
    CHECKPOINTING_PANEL,
    CORE_PANEL,
    DATA_PANEL,
    EVALUATION_PANEL,
    GENERATION_PANEL,
    LOGGING_PANEL,
    LORA_INIT_HELP,
    MEMORY_PANEL,
    MISC_PANEL,
    MODEL_PANEL,
    OPTIMIZATION_PANEL,
    PRECISION_HELP,
    SYSTEM_PROMPT_HELP,
    VLLM_PANEL,
    UmbrellaHelpCommand,
    resolve_precision,
    resolve_system_prompt,
)
from thinkrl.cli.rewards import REMOTE_RM_HELP, build_reward, require_one_reward_source


# `thinkrl grpo --help` lists each option under one of these headings, in this order.
CORE = CORE_PANEL
MODEL = MODEL_PANEL
DATA = DATA_PANEL
GRPO = "Grpo"
GENERATION = GENERATION_PANEL
OPTIMIZATION = OPTIMIZATION_PANEL
MEMORY = MEMORY_PANEL
VLLM = VLLM_PANEL
LOGGING = LOGGING_PANEL
CHECKPOINTING = CHECKPOINTING_PANEL
EVALUATION = EVALUATION_PANEL
MISC = MISC_PANEL

# Kept under this name: main.py registers the command with it.
GRPOCommand = UmbrellaHelpCommand


app = typer.Typer(
    name="grpo",
    help="ThinkRL GRPO Training Command",
    add_completion=False,
    rich_markup_mode="rich",
)


@app.command(name="grpo", cls=GRPOCommand)
def grpo(
    # -- Core
    model: Annotated[str, Option("--model", "-m", help="Model name or path", rich_help_panel=CORE)],
    dataset: Annotated[str, Option("--dataset", "-d", help="Prompt dataset name or path", rich_help_panel=CORE)],
    reward_fn: Annotated[
        str | None,
        Option("--reward-fn", help="Path to reward function (module.py:func_name)", rich_help_panel=CORE),
    ] = None,
    remote_rm_url: Annotated[
        str | None,
        Option("--remote-rm-url", help=REMOTE_RM_HELP, rich_help_panel=CORE),
    ] = None,
    # -- Model
    ref_model: Annotated[
        str | None,
        Option(
            "--ref-model",
            "-r",
            help="Reference model name or path (required when --kl-coeff > 0)",
            rich_help_panel=MODEL,
        ),
    ] = None,
    precision: Annotated[str | None, Option("--precision", help=PRECISION_HELP, rich_help_panel=MODEL)] = None,
    bf16: Annotated[bool | None, Option("--bf16/--no-bf16", hidden=True)] = None,
    fp16: Annotated[bool | None, Option("--fp16/--no-fp16", hidden=True)] = None,
    trust_remote_code: Annotated[
        bool,
        Option(
            "--trust-remote-code/--no-trust-remote-code",
            help="Allow executing custom model code downloaded from the Hub",
            rich_help_panel=MODEL,
        ),
    ] = False,
    # -- Data
    source: Annotated[
        str,
        Option(
            "--source", "-s", help="Dataset source: 'hf' (HuggingFace), 'local', 'json', 'csv'", rich_help_panel=DATA
        ),
    ] = "hf",
    dataset_config: Annotated[
        str | None,
        Option("--dataset-config", help="Dataset config name (e.g., 'main' for gsm8k)", rich_help_panel=DATA),
    ] = None,
    dataset_split: Annotated[
        str, Option("--dataset-split", help="Dataset split to load", rich_help_panel=DATA)
    ] = "train",
    prompt_column: Annotated[
        str, Option("--prompt-column", "-pc", help="Column name for prompts", rich_help_panel=DATA)
    ] = "prompt",
    target_column: Annotated[
        str, Option("--target-column", help="Column name for target answers", rich_help_panel=DATA)
    ] = "answer",
    max_samples: Annotated[
        int | None,
        Option("--max-samples", help="Maximum number of samples to load from dataset", rich_help_panel=DATA),
    ] = None,
    max_length: Annotated[int, Option("--max-length", help="Maximum sequence length", rich_help_panel=DATA)] = 512,
    system_prompt: Annotated[
        str | None, Option("--system-prompt", help=SYSTEM_PROMPT_HELP, rich_help_panel=DATA)
    ] = None,
    chat_template: Annotated[
        bool,
        Option(
            "--chat-template/--no-chat-template",
            help="Render prompts with the tokenizer's chat template (instruct models). "
            "Disable for base models or datasets that are already formatted.",
            rich_help_panel=DATA,
        ),
    ] = True,
    seed: Annotated[int, Option("--seed", help="Random seed for reproducibility", rich_help_panel=DATA)] = 42,
    # -- GRPO
    group_size: Annotated[
        int, Option("--group-size", "-g", help="Completions sampled per prompt (G)", rich_help_panel=GRPO)
    ] = 8,
    clip_epsilon: Annotated[
        float, Option("--clip-epsilon", "--clip-range", help="PPO clipping range", rich_help_panel=GRPO)
    ] = 0.2,
    kl_coeff: Annotated[
        float, Option("--kl-coeff", help="KL penalty coefficient (0 disables ref model)", rich_help_panel=GRPO)
    ] = 0.04,
    updates_per_rollout: Annotated[
        int,
        Option(
            "--updates-per-rollout",
            help="Optimisation passes over each batch of rollouts (mu in the GRPO paper). "
            "Above 1, the clipped ratio starts to matter.",
            rich_help_panel=GRPO,
        ),
    ] = 1,
    num_train_epochs: Annotated[
        int, Option("--num-train-epochs", "--epochs", help="Passes over the prompt dataset", rich_help_panel=GRPO)
    ] = 1,
    max_steps: Annotated[
        int | None,
        Option("--max-steps", help="Stop after N training steps (overrides --epochs)", rich_help_panel=GRPO),
    ] = None,
    # -- Generation
    max_new_tokens: Annotated[
        int, Option("--max-new-tokens", help="Generation budget per completion", rich_help_panel=GENERATION)
    ] = 256,
    # -- Optimization
    learning_rate: Annotated[
        float, Option("--learning-rate", "--lr", help="Learning rate", rich_help_panel=OPTIMIZATION)
    ] = 1e-6,
    per_device_train_batch_size: Annotated[
        int, Option("--batch-size", "-b", help="Per-device batch size", rich_help_panel=OPTIMIZATION)
    ] = 4,
    grad_accum: Annotated[int, Option("--grad-accum", "-ga", hidden=True)] = 1,
    # -- Memory
    lora_r: Annotated[
        int | None, Option("--lora-r", help="LoRA rank (enables LoRA if set)", rich_help_panel=MEMORY)
    ] = None,
    lora_alpha: Annotated[int, Option("--lora-alpha", help="LoRA alpha scaling", rich_help_panel=MEMORY)] = 16,
    lora_init: Annotated[str, Option("--lora-init", help=LORA_INIT_HELP, rich_help_panel=MEMORY)] = "default",
    load_in_4bit: Annotated[
        bool,
        Option(
            "--load-in-4bit/--no-load-in-4bit", help="Load policy model in 4-bit (QLoRA)", rich_help_panel=MEMORY
        ),
    ] = False,
    use_flash_attention: Annotated[
        bool, Option("--flash-attn/--no-flash-attn", help="Use Flash Attention 2", rich_help_panel=MEMORY)
    ] = False,
    gradient_checkpointing: Annotated[
        bool,
        Option(
            "--gradient-checkpointing/--no-gradient-checkpointing",
            help="Enable gradient checkpointing to save memory",
            rich_help_panel=MEMORY,
        ),
    ] = False,
    deepspeed: Annotated[str | None, Option("--deepspeed", hidden=True)] = None,
    # -- vLLM
    use_vllm: Annotated[
        str, Option("--use-vllm", help="Use a vLLM server for generation: true or false", rich_help_panel=VLLM)
    ] = "false",
    vllm_url: Annotated[
        str,
        Option("--vllm-url", help="Address of the vLLM worker started with 'thinkrl-vllm-worker'", rich_help_panel=VLLM),
    ] = "http://localhost:8000",
    vllm_group_port: Annotated[
        int, Option("--vllm-group-port", help="NCCL group port for VLLM sync", rich_help_panel=VLLM)
    ] = 51216,
    vllm_sync_world_size: Annotated[
        int,
        Option("--vllm-sync-world-size", help="Processes participating in the vLLM weight sync", rich_help_panel=VLLM),
    ] = 2,
    # -- Logging
    logging_backend: Annotated[
        str,
        Option(
            "--logging-backend", help="Logging backend: 'tensorboard', 'wandb', or 'none'", rich_help_panel=LOGGING
        ),
    ] = "tensorboard",
    wandb_project: Annotated[
        str, Option("--wandb-project", help="WandB project name (if using wandb)", rich_help_panel=LOGGING)
    ] = "thinkrl-grpo",
    inspect_every: Annotated[
        int,
        Option(
            "--inspect-every",
            help="Print sample prompts, completions and rewards every N steps (0: never)",
            rich_help_panel=LOGGING,
        ),
    ] = 0,
    # -- Checkpointing
    output_dir: Annotated[
        Path, Option("--output-dir", "-o", help="Output directory", rich_help_panel=CHECKPOINTING)
    ] = Path("./grpo_output"),
    save_every: Annotated[
        int,
        Option(
            "--save-every",
            help="Write a checkpoint to OUTPUT_DIR/checkpoints every N steps (0: only the final model)",
            rich_help_panel=CHECKPOINTING,
        ),
    ] = 0,
    max_checkpoints: Annotated[
        int,
        Option("--max-checkpoints", help="Checkpoints kept before the oldest rotates out", rich_help_panel=CHECKPOINTING),
    ] = 5,
    # -- Evaluation
    eval_split: Annotated[
        str | None,
        Option(
            "--eval-split",
            help="Held-out split of the same dataset, scored with the same reward (e.g. 'test')",
            rich_help_panel=EVALUATION,
        ),
    ] = None,
    eval_every: Annotated[
        int, Option("--eval-every", help="Evaluate on --eval-split every N steps", rich_help_panel=EVALUATION)
    ] = 0,
    eval_max_samples: Annotated[
        int | None,
        Option("--eval-max-samples", help="Maximum number of held-out samples to evaluate", rich_help_panel=EVALUATION),
    ] = None,
    # -- Misc
    dry_run: Annotated[
        bool, Option("--dry-run", help="Initialize and validate, but do not train", rich_help_panel=MISC)
    ] = False,
    local_rank: Annotated[int, Option("--local_rank", "--local-rank", hidden=True)] = -1,
):
    """
    Group Relative Policy Optimization (GRPO).

    Critic-free RL algorithm using group-relative advantages.
    Similar to DeepSeek-R1's training approach.

    Example:
        thinkrl grpo \\
            --model Qwen/Qwen2.5-0.5B-Instruct --dataset openai/gsm8k --reward-fn examples/rewards/reward_config.py:reward_fn \\
            --ref-model Qwen/Qwen2.5-0.5B-Instruct \\
            --dataset-config main --prompt-column question \\
            --group-size 8
    """
    typer.echo("=" * 60)
    typer.echo("ThinkRL Group Relative Policy Optimization (GRPO)")
    typer.echo("=" * 60)
    # These three used to be parsed and then ignored. A flag that is silently dropped is
    # worse than one that does not exist, because the run looks configured: --grad-accum
    # was even recorded into the W&B config, so a run was logged as though accumulation
    # had been applied when nothing read it. See #79.
    if grad_accum != 1:
        typer.echo(
            f"Error: --grad-accum={grad_accum} is not supported. GRPOTrainer.train steps the "
            "optimizer once per rollout and no accumulation is implemented, so the value "
            "would be silently ignored. Use --batch-size to change the effective batch.",
            err=True,
        )
        raise typer.Exit(1)

    if deepspeed is not None:
        typer.echo(
            f"Error: --deepspeed={deepspeed} is not supported. GRPO does not have a DeepSpeed "
            "path yet (use torchrun for multi-GPU DDP); see issue #128. "
            "DeepSpeed currently applies to SFT only.",
            err=True,
        )
        raise typer.Exit(1)

    known_backends = ("tensorboard", "wandb", "none")
    if logging_backend not in known_backends:
        typer.echo(
            f"Error: --logging-backend={logging_backend!r} is not one of {known_backends}.",
            err=True,
        )
        raise typer.Exit(1)

    # No reward is an error. This used to fall back to a reward equal to the completion's
    # character length, announced by one warning line: a run that looks configured until
    # someone reads the samples. --remote-rm-url used to win silently over --reward-fn.
    require_one_reward_source(reward_fn=reward_fn, remote_rm_url=remote_rm_url)

    # Anything but "true" used to mean false, so `--use-vllm yes` or `--use-vllm 1` silently
    # generated locally. A value of its own rather than a --use-vllm/--no-use-vllm switch,
    # so the documented `--use-vllm true` keeps working.
    vllm_flag = str(use_vllm).strip().lower()
    if vllm_flag not in ("true", "false", "1", "0", "yes", "no", "on", "off"):
        typer.echo(f"Error: --use-vllm takes true or false, not {use_vllm!r}.", err=True)
        raise typer.Exit(1)
    use_vllm_enabled = vllm_flag in ("true", "1", "yes", "on")

    if updates_per_rollout < 1:
        typer.echo(f"Error: --updates-per-rollout must be at least 1, got {updates_per_rollout}.", err=True)
        raise typer.Exit(1)

    if max_steps is not None and max_steps < 1:
        typer.echo(f"Error: --max-steps must be at least 1, got {max_steps}.", err=True)
        raise typer.Exit(1)

    # Each without the other would be silently ignored: the evaluator only runs with both.
    if eval_every > 0 and not eval_split:
        typer.echo("Error: --eval-every needs --eval-split to say what to evaluate on.", err=True)
        raise typer.Exit(1)
    if eval_split and eval_every <= 0:
        typer.echo("Error: --eval-split needs --eval-every N to say how often to evaluate.", err=True)
        raise typer.Exit(1)

    if kl_coeff > 0 and not ref_model:
        typer.echo("Error: a reference model is required when --kl-coeff > 0 (`--ref-model`).", err=True)
        raise typer.Exit(code=1)

    resolved_precision, use_bf16, use_fp16 = resolve_precision(precision=precision, bf16=bf16, fp16=fp16)

    from thinkrl.utils import set_seed

    set_seed(seed)
    typer.echo(f"Model: {model}")
    typer.echo(f"Ref Model: {ref_model if ref_model else 'none (KL disabled)'}")
    typer.echo(f"Dataset: {dataset}")
    typer.echo(f"Dataset Source: {source}")
    typer.echo(f"Output: {output_dir}")
    typer.echo(f"Group Size: {group_size}")
    typer.echo(f"Learning rate: {learning_rate}")
    typer.echo(f"Clip Epsilon: {clip_epsilon}")
    typer.echo(f"LoRA Rank: {lora_r} (alpha={lora_alpha}, init={lora_init})" if lora_r else "LoRA: Disabled")
    typer.echo(f"KL Coeff: {kl_coeff}")
    typer.echo(f"Epochs: {num_train_epochs}" + (f" (capped at {max_steps} steps)" if max_steps else ""))
    typer.echo(f"Updates per rollout: {updates_per_rollout}")
    typer.echo(f"Max new tokens: {max_new_tokens}")
    typer.echo(f"Batch size: {per_device_train_batch_size}")
    typer.echo(f"Precision: {resolved_precision}")
    typer.echo(f"VLLM Enabled: {use_vllm_enabled}")
    typer.echo(f"Logging Backend: {logging_backend}")
    typer.echo(f"Max Length: {max_length}")
    typer.echo(f"Max Samples: {max_samples if max_samples else 'All'}")
    system_prompt = resolve_system_prompt(system_prompt)
    typer.echo(f"System Prompt: {system_prompt}")
    typer.echo()

    # Load reward before models so a typo in --reward-fn fails immediately.
    reward_func_callable = build_reward(reward_fn, remote_rm_url)

    from thinkrl.algorithms.grpo import GRPOConfig
    from thinkrl.data.datasets import RLHFDataset
    from thinkrl.models.loader import get_model
    from thinkrl.training.grpo_trainer import GRPOTrainer
    from thinkrl.utils.distributed_util import get_local_rank, init_distributed

    init_distributed()
    local_rank = get_local_rank()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    typer.echo("Loading models...")
    policy_model = get_model(
        model,
        model_type="actor",
        bf16=use_bf16,
        fp16=use_fp16,
        load_in_4bit=load_in_4bit,
        trust_remote_code=trust_remote_code,
        lora_rank=lora_r if lora_r else 0,
        lora_alpha=lora_alpha,
        lora_init_type=lora_init,
        use_flash_attention=use_flash_attention,
        device_map={"": local_rank} if torch.cuda.is_available() else None,
    )
    if gradient_checkpointing:
        policy_model.gradient_checkpointing_enable()
        typer.echo("Gradient checkpointing enabled for policy model.")

    ref_model_inst = (
        get_model(
            ref_model,
            model_type="ref",
            bf16=use_bf16,
            fp16=use_fp16,
            trust_remote_code=trust_remote_code,
            use_flash_attention=use_flash_attention,
            device_map={"": local_rank} if torch.cuda.is_available() else None,
        )
        if ref_model
        else None
    )

    tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left", trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    typer.echo(f"Loading dataset: {dataset} (source={source}, split={dataset_split}, config={dataset_config})")
    train_dataset = RLHFDataset(
        dataset_name_or_path=dataset,
        tokenizer=tokenizer,
        split=dataset_split,
        prompt_column=prompt_column,
        source=source,
        max_length=max_length,
        max_samples=max_samples,
        target_column=target_column,
        dataset_config=dataset_config,
        system_prompt=system_prompt,
        apply_chat_template=chat_template,
    )

    eval_dataset = None
    if eval_split:
        typer.echo(f"Loading held-out split: {eval_split}")
        eval_dataset = RLHFDataset(
            dataset_name_or_path=dataset,
            tokenizer=tokenizer,
            split=eval_split,
            prompt_column=prompt_column,
            source=source,
            max_length=max_length,
            max_samples=eval_max_samples,
            target_column=target_column,
            dataset_config=dataset_config,
            system_prompt=system_prompt,
            apply_chat_template=chat_template,
        )

    metric_logger = None
    wandb_started = False
    if logging_backend == "wandb" and local_rank == 0:
        try:
            import wandb

            wandb.init(
                project=wandb_project,
                config={
                    "model": model,
                    "dataset": dataset,
                    "learning_rate": learning_rate,
                    "batch_size": per_device_train_batch_size,
                    "lora_r": lora_r,
                    "epochs": num_train_epochs,
                    "updates_per_rollout": updates_per_rollout,
                    "group_size": group_size,
                    "max_new_tokens": max_new_tokens,
                    "precision": resolved_precision,
                },
            )
            wandb_started = True
            typer.echo(f"W&B initialized: project={wandb_project}")
        except ImportError:
            typer.echo("Error: wandb not installed. Run 'pip install wandb'.")
    elif logging_backend == "tensorboard" and local_rank == 0:
        # The default value, which logged nothing at all until now, despite
        # TensorBoardLogger existing and being covered by its own tests.
        #
        # Tolerated rather than fatal, matching the wandb branch above: tensorboard is an
        # optional dependency and this is the *default* backend, so raising here would
        # break every run on a machine that simply does not have it installed.
        try:
            from thinkrl.logging.tensorboard import TensorBoardLogger

            metric_logger = TensorBoardLogger(log_dir=f"{output_dir}/tensorboard")
            metric_logger.log_hyperparams(
                {
                    "model": model,
                    "dataset": dataset,
                    "learning_rate": learning_rate,
                    "batch_size": per_device_train_batch_size,
                    "lora_r": lora_r,
                    "epochs": num_train_epochs,
                    "updates_per_rollout": updates_per_rollout,
                    "group_size": group_size,
                    "max_new_tokens": max_new_tokens,
                    "precision": resolved_precision,
                }
            )
            typer.echo(f"TensorBoard logging to {output_dir}/tensorboard")
        except ImportError:
            typer.echo("Warning: tensorboard not installed, metrics will not be logged. pip install tensorboard")

    trainer = GRPOTrainer(
        model=policy_model,
        ref_model=ref_model_inst,
        tokenizer=tokenizer,
        dataset=train_dataset,
        reward_fn=reward_func_callable,
        config=GRPOConfig(
            learning_rate=learning_rate,
            group_size=group_size,
            clip_epsilon=clip_epsilon,
            beta=kl_coeff,
            # --epochs used to set this too, so asking for three passes over the data also
            # ran three optimisation passes over every rollout.
            n_epochs=updates_per_rollout,
        ),
        generation_config=GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            num_return_sequences=group_size,
        ),
        use_vllm=use_vllm_enabled,
        vllm_group_port=vllm_group_port,
        vllm_url=vllm_url,
        vllm_sync_world_size=vllm_sync_world_size,
        precision=resolved_precision,
    )

    if dry_run:
        if metric_logger is not None:
            metric_logger.finish()
        if wandb_started:
            import wandb

            if wandb.run is not None:
                wandb.finish()
        typer.echo("Dry run: exiting before training.")
        raise typer.Exit(0)

    typer.echo("Starting training loop...")
    per_device_train_batch_size = int(per_device_train_batch_size)
    dataset_len = int(len(train_dataset))
    total_steps = max_steps if max_steps is not None else num_train_epochs * dataset_len // per_device_train_batch_size
    if total_steps == 0:
        typer.echo(
            f"Error: {dataset_len} samples over {num_train_epochs} epoch(s) at batch size "
            f"{per_device_train_batch_size} gives 0 training steps. Lower --batch-size or "
            f"raise --max-samples.",
            err=True,
        )
        raise typer.Exit(code=1)
    try:
        trainer.train(
            steps=total_steps,
            batch_size=per_device_train_batch_size,
            inspect_every=inspect_every,
            checkpoint_dir=str(output_dir / "checkpoints") if save_every > 0 else None,
            save_every=save_every,
            max_checkpoints=max_checkpoints,
            eval_dataset=eval_dataset,
            eval_every=eval_every,
            eval_max_new_tokens=max_new_tokens,
            metric_logger=metric_logger,
        )
    finally:
        if metric_logger is not None:
            metric_logger.finish()
        if wandb_started:
            import wandb

            if wandb.run is not None:
                wandb.finish()

    typer.echo("Training complete.")

    # Save model
    if output_dir and local_rank == 0:
        os.makedirs(output_dir, exist_ok=True)
        policy_model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        typer.echo(f"Model saved to {output_dir}")


def main():
    app()


if __name__ == "__main__":
    main()
