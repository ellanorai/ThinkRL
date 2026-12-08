"""
ThinkRL CLI Main
================

Command-line interface for ThinkRL RLHF training.

Commands:
    train     - Run RLHF training with config file
    sft       - Supervised Fine-Tuning (like trl sft)
    dpo       - Direct Preference Optimization
    ppo       - Proximal Policy Optimization
    dapo      - Decoupled Clip and Dynamic Sampling Policy Optimization
    vapo      - Value-model-based Augmented PPO
    prime     - Process Reinforcement through Implicit Rewards
    dr-grpo   - Dr.GRPO (GRPO without group-normalization bias)
    grpo      - Group Relative Policy Optimization
    reward    - Train reward model
    generate  - Generate rollouts
    merge     - Merge LoRA adapters
    info      - Show configuration info

Author: EllanorAI
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
from typing import Annotated


# Optional typer support
try:
    import typer
    from typer import Argument, Option

    TYPER_AVAILABLE = True
except ImportError:
    TYPER_AVAILABLE = False
    typer = None
    Argument = None
    Option = None


logger = logging.getLogger(__name__)


# Algorithms `thinkrl train` can drive today. The rest are registered but have no trainer
# wired to a configuration, so naming them explicitly is better than a generic failure.
TRAINABLE_FROM_CONFIG = {"grpo"}


# Re-exported rather than redefined: tests/test_cli/test_cli_quality_of_life.py imports
# _is_stub from here, and two copies of "which algorithms are real" would drift.
from thinkrl.algorithms import is_stub as _is_stub  # noqa: E402
from thinkrl.cli.options import (  # noqa: E402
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
    UmbrellaHelpGroup,
    resolve_precision,
    resolve_system_prompt,
)
from thinkrl.cli.rewards import (  # noqa: E402
    REMOTE_RM_HELP,
    build_reward,
    load_reward_fn,
    require_one_reward_source,
)


REINFORCE_PP_PANEL = "Reinforce_pp"


def _resolve_algorithm_name(cfg) -> str:
    algorithm = cfg.algorithm
    if algorithm is None:
        raise ValueError("config has no `algorithm` section, so there is nothing to train")
    name = algorithm.get("name") if isinstance(algorithm, dict) else getattr(algorithm, "name", None)
    if not name:
        raise ValueError("config `algorithm` section has no `name`")
    return str(name).lower()


def _algorithm_field(cfg, field: str, default):
    algorithm = cfg.algorithm
    if isinstance(algorithm, dict):
        return algorithm.get(field, default)
    return getattr(algorithm, field, default)


def _run_training(cfg, resume=None) -> None:
    """Build a trainer from a configuration and run it.

    Kept deliberately narrow: only algorithms with a trainer that takes a config are
    accepted, and anything else fails by name rather than doing nothing.
    """
    if resume:
        # Checked before anything expensive is loaded: refusing after a model download
        # would waste minutes to report a flag we could reject immediately.
        typer.echo(f"Error: --resume is not implemented for `train` yet (got {resume}).", err=True)
        typer.echo("       See https://github.com/ellanorai/ThinkRL/issues/103", err=True)
        raise typer.Exit(code=1)

    name = _resolve_algorithm_name(cfg)
    if name not in TRAINABLE_FROM_CONFIG:
        supported = ", ".join(sorted(TRAINABLE_FROM_CONFIG))
        typer.echo(
            f"Error: `thinkrl train` cannot drive `{name}` from a config yet. "
            f"Supported: {supported}.",
            err=True,
        )
        typer.echo(
            "       Use the dedicated CLI if one exists (`thinkrl grpo`, `thinkrl star`), "
            "or see https://github.com/ellanorai/ThinkRL/issues/118",
            err=True,
        )
        raise typer.Exit(code=1)

    from transformers import AutoTokenizer

    from thinkrl.algorithms.grpo import GRPOConfig
    from thinkrl.data.datasets import RLHFDataset
    from thinkrl.models.loader import get_model
    from thinkrl.training.grpo_trainer import GRPOTrainer

    if not cfg.data.dataset:
        typer.echo("Error: config `data.dataset` is required to train.", err=True)
        raise typer.Exit(code=1)

    if not cfg.data.reward_fn:
        # The trainer used to get a placeholder reward, the completion's character length,
        # because the schema had nowhere to name one.
        typer.echo(
            "Error: config `data.reward_fn` is required to train: path/to/module.py:func_name.",
            err=True,
        )
        raise typer.Exit(code=1)

    # Load reward before models so a typo in data.reward_fn fails immediately.
    reward_fn = load_reward_fn(cfg.data.reward_fn)

    ref_name = cfg.model.ref_model_name_or_path or cfg.model.name_or_path
    resolved_precision = "fp16" if cfg.distributed.fp16 else ("bf16" if cfg.distributed.bf16 else "fp32")

    typer.echo("Loading tokenizer and models...")
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.name_or_path,
        padding_side="left",
        trust_remote_code=cfg.model.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = dict(
        bf16=resolved_precision == "bf16",
        fp16=resolved_precision == "fp16",
        trust_remote_code=cfg.model.trust_remote_code,
        use_flash_attention=cfg.model.use_flash_attention,
    )
    policy_model = get_model(cfg.model.name_or_path, model_type="actor", **model_kwargs)
    ref_model = get_model(ref_name, model_type="ref", **model_kwargs)

    if cfg.model.gradient_checkpointing and hasattr(policy_model, "gradient_checkpointing_enable"):
        policy_model.gradient_checkpointing_enable()

    typer.echo(f"Loading dataset: {cfg.data.dataset}")
    dataset = RLHFDataset(
        dataset_name_or_path=cfg.data.dataset,
        tokenizer=tokenizer,
        split=cfg.data.dataset_split,
        prompt_column=cfg.data.prompt_column,
        target_column=cfg.data.target_column,
        max_length=cfg.data.max_length,
    )

    trainer = GRPOTrainer(
        model=policy_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=dataset,
        reward_fn=reward_fn,
        config=GRPOConfig(
            learning_rate=_algorithm_field(cfg, "learning_rate", 1e-6),
            group_size=_algorithm_field(cfg, "group_size", 8),
            beta=_algorithm_field(cfg, "beta", 0.04),
            n_epochs=_algorithm_field(cfg, "n_epochs", 1),
        ),
        precision=resolved_precision,
    )

    batch_size = cfg.distributed.micro_batch_size
    steps = max(1, len(dataset) // max(1, batch_size))
    typer.echo(f"Training for {steps} steps at batch size {batch_size}...")

    trainer.train(
        steps=steps,
        batch_size=batch_size,
        checkpoint_dir=cfg.logging.output_dir,
        save_every=cfg.logging.save_every_n_steps,
        max_checkpoints=cfg.logging.save_total_limit,
    )

    typer.echo(f"Training complete. Checkpoints in {cfg.logging.output_dir}")


def _check_typer():
    """Check if typer is available."""
    if not TYPER_AVAILABLE:
        logger.error("Error: typer is required for CLI. Install with: pip install typer")
        sys.exit(1)


# Create app if typer is available
if TYPER_AVAILABLE:
    app = typer.Typer(
        name="thinkrl",
        help="ThinkRL: RLHF Training Framework for Reasoning Models",
        add_completion=True,
        # Plain text, as each command's own help is (UmbrellaHelpCommand): no Rich boxes.
        rich_markup_mode=None,
        # --Model in help, any case accepted when typed, as in every command.
        cls=UmbrellaHelpGroup,
    )

    def _version_callback(value: bool):
        if value:
            import thinkrl

            typer.echo(f"thinkrl {thinkrl.__version__}")
            raise typer.Exit()

    def _not_implemented(command: str, issue: int) -> None:
        """Exit non-zero from a command that has no implementation.

        Printing a note and returning 0 makes an unimplemented command indistinguishable
        from a completed one in a script or a CI job.
        """
        typer.echo(f"Error: `thinkrl {command}` is not implemented yet.", err=True)
        typer.echo(f"       Tracking issue: https://github.com/ellanorai/ThinkRL/issues/{issue}", err=True)
        typer.echo("       `thinkrl info` lists what is implemented.", err=True)
        raise typer.Exit(code=1)

    @app.command(cls=UmbrellaHelpCommand)
    def train(
        config: Annotated[Path, Option("--config", "-c", help="Path to config YAML/JSON file")],
        overrides: Annotated[list[str] | None, Option("--override", "-o", help="Config overrides (key=value)")] = None,
        resume: Annotated[Path | None, Option("--resume", "-r", help="Path to checkpoint to resume from")] = None,
        dry_run: Annotated[bool, Option("--dry-run", help="Validate config without running")] = False,
    ):
        """
        Run RLHF training with the specified configuration.

        Example:
            thinkrl train --config configs/ppo.yaml
            thinkrl train -c configs/ppo.yaml -o algorithm.learning_rate=1e-5
        """
        from thinkrl.config import load_config, merge_configs

        # Load config
        cfg = load_config(config)

        # Apply overrides
        if overrides:
            override_dict = {}
            for override in overrides:
                if "=" not in override:
                    typer.echo(f"Invalid override format: {override} (expected key=value)")
                    raise typer.Exit(1)
                key, value = override.split("=", 1)
                # Try to parse as JSON for proper typing
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    pass  # Keep as string
                override_dict[key] = value
            cfg = merge_configs(cfg, override_dict)

        # Validate
        errors = cfg.validate()
        if errors:
            typer.echo("Configuration errors:")
            for error in errors:
                typer.echo(f"  - {error}")
            raise typer.Exit(1)

        if dry_run:
            typer.echo("Configuration is valid!")
            typer.echo(json.dumps(cfg.to_dict(), indent=2))
            return

        # Run training
        typer.echo(f"Starting training with algorithm: {cfg.algorithm.name}")
        typer.echo(f"Model: {cfg.model.name_or_path}")
        typer.echo(f"Strategy: {cfg.distributed.strategy}")

        _run_training(cfg, resume=resume)

    @app.command(cls=UmbrellaHelpCommand)
    def generate(
        model: Annotated[str, Option("--model", "-m", help="Model name or path")],
        prompts: Annotated[Path, Option("--prompts", "-p", help="Path to prompts JSONL file")],
        output: Annotated[Path, Option("--output", "-o", help="Output path for generations")] = Path(
            "outputs/generations.jsonl"
        ),
        max_new_tokens: Annotated[int, Option("--max-new-tokens", help="Maximum tokens to generate")] = 512,
        temperature: Annotated[float, Option("--temperature", "-t", help="Sampling temperature")] = 0.7,
        batch_size: Annotated[int, Option("--batch-size", "-b", help="Batch size")] = 8,
    ):
        """
        Generate completions for prompts.

        Example:
            thinkrl generate --model meta-llama/Llama-3.1-8B --prompts data/prompts.jsonl
        """
        typer.echo(f"Generating from model: {model}")
        typer.echo(f"Prompts: {prompts}")
        typer.echo(f"Output: {output}")

        _not_implemented("generate", 65)

    @app.command(cls=UmbrellaHelpCommand)
    def merge(
        base_model: Annotated[str, Option("--base-model", help="Base model name or path")],
        adapter: Annotated[Path, Option("--adapter", "-a", help="Path to LoRA adapter")],
        output: Annotated[Path, Option("--output", "-o", help="Output path for merged model")],
        push_to_hub: Annotated[
            str | None, Option("--push-to-hub", help="Push merged model to HuggingFace Hub")
        ] = None,
        trust_remote_code: Annotated[
            bool, Option("--trust-remote-code/--no-trust-remote-code", help="Allow executing custom model code")
        ] = False,
    ):
        """
        Merge LoRA adapter weights into base model.

        Example:
            thinkrl merge --base-model meta-llama/Llama-3.1-8B --adapter ./adapter --output ./merged
        """
        from thinkrl.peft import is_peft_available, merge_lora_weights

        if not is_peft_available():
            typer.echo("Error: peft library required. Install with: pip install peft")
            raise typer.Exit(1)

        typer.echo(f"Merging adapter: {adapter}")
        typer.echo(f"Base model: {base_model}")
        typer.echo(f"Output: {output}")

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            from peft import PeftModel

            # Load base model
            typer.echo("Loading base model...")
            model = AutoModelForCausalLM.from_pretrained(
                base_model,
                device_map="auto",
                trust_remote_code=trust_remote_code,
                torch_dtype="auto",
            )
            tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=trust_remote_code)

            # Load adapter
            typer.echo("Loading adapter...")
            model = PeftModel.from_pretrained(model, adapter)

            # Merge
            typer.echo("Merging weights...")
            merged_model = merge_lora_weights(model)

            # Save
            typer.echo(f"Saving to {output}...")
            merged_model.save_pretrained(output, safe_serialization=True)
            tokenizer.save_pretrained(output)

            # Push to hub if requested
            if push_to_hub:
                typer.echo(f"Pushing to hub: {push_to_hub}")
                merged_model.push_to_hub(push_to_hub)
                tokenizer.push_to_hub(push_to_hub)

            typer.echo("Done!")

        except Exception as e:
            typer.echo(f"Error: {e}")
            raise typer.Exit(1) from e

    @app.command(cls=UmbrellaHelpCommand)
    def info(
        config: Annotated[Path | None, Option("--config", "-c", help="Show config file info")] = None,
    ):
        """
        Show ThinkRL information.

        Example:
            thinkrl info
            thinkrl info --config configs/ppo.yaml
        """
        import thinkrl

        typer.echo(f"ThinkRL v{thinkrl.__version__}")
        typer.echo()

        # Show available algorithms
        from thinkrl.algorithms import ALGORITHMS

        # Some registered algorithms raise NotImplementedError from __init__ (see #76),
        # so listing every registry key as available contradicts what they do.
        implemented, stubs = [], []
        for name, cls in ALGORITHMS.items():
            (stubs if _is_stub(cls) else implemented).append(name)

        typer.echo("Available algorithms:")
        for name in implemented:
            typer.echo(f"  - {name}")
        if stubs:
            typer.echo()
            typer.echo("Registered but not implemented (raise NotImplementedError):")
            for name in stubs:
                typer.echo(f"  - {name}")
        typer.echo()

        # Show config if provided
        if config:
            from thinkrl.config import load_config

            cfg = load_config(config)
            typer.echo(f"Configuration from: {config}")
            typer.echo(json.dumps(cfg.to_dict(), indent=2))

        # Check dependencies
        typer.echo("Dependencies:")

        try:
            import torch

            typer.echo(f"  - PyTorch: {torch.__version__}")
            typer.echo(f"    CUDA available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                typer.echo(f"    CUDA version: {torch.version.cuda}")
        except ImportError:
            typer.echo("  - PyTorch: NOT INSTALLED")

        try:
            import transformers

            typer.echo(f"  - Transformers: {transformers.__version__}")
        except ImportError:
            typer.echo("  - Transformers: NOT INSTALLED")

        try:
            import peft

            typer.echo(f"  - PEFT: {peft.__version__}")
        except ImportError:
            typer.echo("  - PEFT: NOT INSTALLED")

        try:
            import deepspeed

            typer.echo(f"  - DeepSpeed: {deepspeed.__version__}")
        except ImportError:
            typer.echo("  - DeepSpeed: NOT INSTALLED")

    # =========================================================================
    # TRL-style single-command training interfaces
    # =========================================================================

    @app.command(cls=UmbrellaHelpCommand)
    def sft(
        model: Annotated[str, Option("--model", "-m", help="Model name or path")],
        dataset: Annotated[str, Option("--dataset", "-d", help="Dataset name or path")],
        prompt_column: Annotated[str, Option("--prompt-column", "-pc", help="Column name for prompts")] = "prompt",
        response_column: Annotated[
            str, Option("--response-column", help="Column name for responses (the SFT target)")
        ] = "response",
        source: Annotated[
            str, Option("--source", "-s", help="Dataset source: 'hf' (HuggingFace), 'local', 'json', 'csv'")
        ] = "hf",
        dataset_split: Annotated[str, Option("--dataset-split", help="Dataset split to load")] = "train",
        dataset_config: Annotated[
            str | None, Option("--dataset-config", help="Dataset config name")
        ] = None,
        max_samples: Annotated[
            int | None, Option("--max-samples", help="Maximum number of samples to load from dataset")
        ] = None,
        chat_template: Annotated[
            bool,
            Option(
                "--chat-template/--no-chat-template",
                help="Render prompt/response with the tokenizer's chat template (instruct models)",
            ),
        ] = True,
        output_dir: Annotated[str, Option("--output-dir", "-o", help="Output directory")] = "./sft_output",
        max_seq_length: Annotated[int, Option("--max-seq-length", help="Maximum sequence length")] = 2048,
        learning_rate: Annotated[float, Option("--learning-rate", "--lr", help="Learning rate")] = 2e-5,
        num_train_epochs: Annotated[
            int, Option("--num-train-epochs", "--epochs", help="Number of training epochs")
        ] = 3,
        per_device_train_batch_size: Annotated[int, Option("--batch-size", "-b", help="Per-device batch size")] = 4,
        gradient_accumulation_steps: Annotated[
            int, Option("--gradient-accumulation-steps", "--gas", help="Gradient accumulation steps")
        ] = 1,
        lora_r: Annotated[int | None, Option("--lora-r", help="LoRA rank (enables LoRA if set)")] = None,
        precision: Annotated[str | None, Option("--precision", help=PRECISION_HELP)] = None,
        bf16: Annotated[bool | None, Option("--bf16/--no-bf16", hidden=True)] = None,
        fp16: Annotated[bool | None, Option("--fp16/--no-fp16", hidden=True)] = None,
        packing: Annotated[bool, Option("--packing/--no-packing", help="Use sequence packing")] = False,
        deepspeed: Annotated[str | None, Option("--deepspeed", help="Path to DeepSpeed configuration file")] = None,
        resume: Annotated[
            str | None, Option("--resume", help="Resume from a checkpoint directory written by a previous run")
        ] = None,
        trust_remote_code: Annotated[
            bool,
            Option(
                "--trust-remote-code/--no-trust-remote-code",
                help="Allow executing custom model code downloaded from the Hub",
            ),
        ] = False,
        push_to_hub: Annotated[str | None, Option("--push-to-hub", help="Push to HuggingFace Hub repo")] = None,
        dry_run: Annotated[bool, Option("--dry-run", help="Initialize and validate, but do not train")] = False,
    ):
        """
        Supervised Fine-Tuning (SFT) - Similar to `trl sft`.

        Train a model on instruction-response pairs.

        Example:
            thinkrl sft --model meta-llama/Llama-3.1-8B --dataset tatsu-lab/alpaca --response-column output
            thinkrl sft -m meta-llama/Llama-3.2-1B -d imdb --epochs 1 --lora-r 8
        """
        resolved_precision, use_bf16, use_fp16 = resolve_precision(precision=precision, bf16=bf16, fp16=fp16)

        typer.echo("=" * 60)
        typer.echo("ThinkRL Supervised Fine-Tuning (SFT)")
        typer.echo("=" * 60)
        typer.echo(f"Model: {model}")
        typer.echo(f"Dataset: {dataset} (source={source}, split={dataset_split})")
        typer.echo(f"Output: {output_dir}")
        typer.echo(f"Max seq length: {max_seq_length}")
        typer.echo(f"Learning rate: {learning_rate}")
        typer.echo(f"Epochs: {num_train_epochs}")
        typer.echo(f"Batch size: {per_device_train_batch_size}")
        typer.echo(f"Gradient accumulation: {gradient_accumulation_steps}")
        typer.echo(f"LoRA rank: {lora_r if lora_r else 'Disabled'}")
        typer.echo(f"Precision: {resolved_precision}")
        typer.echo(f"Packing: {packing}")
        typer.echo(f"Resume: {resume if resume else 'no'}")
        typer.echo()

        import torch
        from transformers import AutoTokenizer

        from thinkrl.data.datasets import RLHFDataset
        from thinkrl.models.loader import get_model
        from thinkrl.training.sft_trainer import SFTConfig, SFTTrainer

        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        typer.echo(f"Loading dataset: {dataset}")
        train_dataset = RLHFDataset(
            dataset_name_or_path=dataset,
            tokenizer=tokenizer,
            prompt_column=prompt_column,
            response_column=response_column,
            source=source,
            split=dataset_split,
            dataset_config=dataset_config,
            max_length=max_seq_length,
            max_samples=max_samples,
            apply_chat_template=chat_template,
        )

        def sft_collator(batch: list[dict]) -> dict[str, torch.Tensor]:
            """Right-pad input_ids/attention_mask, then mask every prompt token out of
            labels using the prompt_length RLHFDataset records in SFT mode (#193):
            without it, loss would also train on reproducing the prompt."""
            pad_id = tokenizer.pad_token_id
            input_ids = torch.nn.utils.rnn.pad_sequence(
                [x["input_ids"] for x in batch], batch_first=True, padding_value=pad_id
            )
            attention_mask = torch.nn.utils.rnn.pad_sequence(
                [x["attention_mask"] for x in batch], batch_first=True, padding_value=0
            )
            labels = input_ids.clone()
            for i, x in enumerate(batch):
                labels[i, : x.get("prompt_length", 0)] = -100
            labels = labels.masked_fill(attention_mask == 0, -100)
            return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

        from thinkrl.utils.distributed_util import get_local_rank

        typer.echo("Loading model...")
        model_inst = get_model(
            model,
            model_type="actor",
            bf16=use_bf16,
            fp16=use_fp16,
            lora_rank=lora_r if lora_r else 0,
            trust_remote_code=trust_remote_code,
            device_map={"": get_local_rank()} if torch.cuda.is_available() else None,
        )

        trainer = SFTTrainer(
            model=model_inst,
            args=SFTConfig(
                learning_rate=learning_rate,
                num_train_epochs=num_train_epochs,
                per_device_train_batch_size=per_device_train_batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                max_seq_length=max_seq_length,
                bf16=use_bf16,
                fp16=use_fp16,
                packing=packing,
                output_dir=output_dir,
                deepspeed=deepspeed,
            ),
            train_dataset=train_dataset,
            tokenizer=tokenizer,
            data_collator=sft_collator,
            packing=packing,
            max_seq_length=max_seq_length,
        )

        if dry_run:
            typer.echo("Dry run: exiting before training.")
            raise typer.Exit(0)

        typer.echo("Starting training loop...")
        trainer.train(resume_from_checkpoint=resume)
        typer.echo("Training complete.")

        if push_to_hub:
            typer.echo(f"Pushing to hub: {push_to_hub}")
            model_inst.save_pretrained(output_dir)
            tokenizer.push_to_hub(push_to_hub)
            model_inst.push_to_hub(push_to_hub)

    @app.command(cls=UmbrellaHelpCommand)
    def dpo(
        model: Annotated[str, Option("--model", "-m", help="Model name or path")],
        dataset: Annotated[str, Option("--dataset", "-d", help="Preference dataset name or path")],
        ref_model: Annotated[
            str | None, Option("--ref-model", help="Reference model (defaults to a frozen copy of --model)")
        ] = None,
        prompt_column: Annotated[str, Option("--prompt-column", "-pc", help="Column name for prompts")] = "prompt",
        chosen_column: Annotated[
            str, Option("--chosen-column", help="Column name for the preferred response")
        ] = "chosen",
        rejected_column: Annotated[
            str, Option("--rejected-column", help="Column name for the dispreferred response")
        ] = "rejected",
        source: Annotated[str, Option("--source", "-s", help="Dataset source: 'hf', 'local', 'json', 'csv'")] = "hf",
        dataset_split: Annotated[str, Option("--dataset-split", help="Dataset split to load")] = "train",
        dataset_config: Annotated[str | None, Option("--dataset-config", help="Dataset config name")] = None,
        max_samples: Annotated[int | None, Option("--max-samples", help="Max samples to load")] = None,
        max_length: Annotated[int, Option("--max-length", help="Max sequence length")] = 512,
        output_dir: Annotated[Path, Option("--output-dir", "-o", help="Output directory")] = Path("./dpo_output"),
        beta: Annotated[float, Option("--beta", help="DPO beta (KL temperature) parameter")] = 0.1,
        learning_rate: Annotated[float, Option("--learning-rate", "--lr", help="Learning rate")] = 1e-6,
        num_train_epochs: Annotated[
            int, Option("--num-train-epochs", "--epochs", help="Number of training epochs")
        ] = 1,
        per_device_train_batch_size: Annotated[int, Option("--batch-size", "-b", help="Per-device batch size")] = 4,
        loss_type: Annotated[str, Option("--loss-type", help="Loss type: sigmoid, hinge, ipo")] = "sigmoid",
        lora_r: Annotated[int | None, Option("--lora-r", help="LoRA rank (enables LoRA if set)")] = None,
        precision: Annotated[str | None, Option("--precision", help=PRECISION_HELP)] = None,
        bf16: Annotated[bool | None, Option("--bf16/--no-bf16", hidden=True)] = None,
        fp16: Annotated[bool | None, Option("--fp16/--no-fp16", hidden=True)] = None,
        trust_remote_code: Annotated[bool, Option("--trust-remote-code/--no-trust-remote-code")] = False,
        dry_run: Annotated[bool, Option("--dry-run", help="Initialize and validate, but do not train")] = False,
    ):
        """
        Direct Preference Optimization (DPO) - Similar to `trl dpo`.

        Train a model on preference pairs (chosen vs rejected).

        Example:
            thinkrl dpo --model meta-llama/Llama-3.1-8B --dataset Anthropic/hh-rlhf
            thinkrl dpo -m meta-llama/Llama-3.2-1B -d argilla/dpo-mix-7k --beta 0.1 --lora-r 8
        """
        resolved_precision, use_bf16, use_fp16 = resolve_precision(precision=precision, bf16=bf16, fp16=fp16)

        typer.echo("=" * 60)
        typer.echo("ThinkRL Direct Preference Optimization (DPO)")
        typer.echo("=" * 60)
        typer.echo(f"Model: {model}")
        typer.echo(f"Dataset: {dataset} (source={source}, split={dataset_split})")
        typer.echo(f"Output: {output_dir}")
        typer.echo(f"Beta: {beta}")
        typer.echo(f"Loss type: {loss_type}")
        typer.echo(f"Learning rate: {learning_rate}")
        typer.echo(f"Epochs: {num_train_epochs}")
        typer.echo(f"Batch size: {per_device_train_batch_size}")
        typer.echo(f"LoRA rank: {lora_r if lora_r else 'Disabled'}")
        typer.echo(f"Precision: {resolved_precision}")
        typer.echo()

        import copy

        import torch
        from transformers import AutoTokenizer

        from thinkrl.algorithms.dpo import DPOAlgorithm, DPOConfig
        from thinkrl.data.datasets import PreferenceDataset
        from thinkrl.models.loader import get_model
        from thinkrl.training.dpo_trainer import DPOTrainer, DPOTrainerConfig
        from thinkrl.utils.distributed_util import get_local_rank

        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        typer.echo(f"Loading dataset: {dataset}")
        train_dataset = PreferenceDataset(
            dataset_name_or_path=dataset,
            tokenizer=tokenizer,
            prompt_column=prompt_column,
            chosen_column=chosen_column,
            rejected_column=rejected_column,
            source=source,
            split=dataset_split,
            dataset_config=dataset_config,
            max_length=max_length,
            max_samples=max_samples,
        )

        typer.echo("Loading policy model...")
        policy_model = get_model(
            model,
            model_type="actor",
            bf16=use_bf16,
            fp16=use_fp16,
            lora_rank=lora_r or 0,
            trust_remote_code=trust_remote_code,
            device_map={"": get_local_rank()} if torch.cuda.is_available() else None,
        )

        if ref_model is not None:
            typer.echo(f"Loading reference model: {ref_model}")
            ref_model_inst = get_model(
                ref_model,
                model_type="ref",
                bf16=use_bf16,
                fp16=use_fp16,
                trust_remote_code=trust_remote_code,
                device_map={"": get_local_rank()} if torch.cuda.is_available() else None,
            )
        else:
            typer.echo("No --ref-model given, cloning --model as a frozen reference.")
            ref_model_inst = copy.deepcopy(policy_model)
            ref_model_inst.eval()
            for param in ref_model_inst.parameters():
                param.requires_grad = False

        algorithm = DPOAlgorithm(
            policy_model=policy_model,
            ref_model=ref_model_inst,
            config=DPOConfig(
                learning_rate=learning_rate,
                beta=beta,
                loss_type=loss_type,
            ),
            precision=resolved_precision,
        )

        trainer = DPOTrainer(
            algorithm=algorithm,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            args=DPOTrainerConfig(
                num_train_epochs=num_train_epochs,
                per_device_train_batch_size=per_device_train_batch_size,
                output_dir=str(output_dir),
            ),
        )

        if dry_run:
            typer.echo("Dry run: exiting before training.")
            raise typer.Exit(0)

        typer.echo("Starting training loop...")
        trainer.train()
        trainer.save_model()
        typer.echo("Training complete.")

    from thinkrl.cli.dapo import dapo as dapo_cmd
    from thinkrl.cli.dr_grpo import dr_grpo as dr_grpo_cmd
    from thinkrl.cli.grpo import GRPOCommand
    from thinkrl.cli.grpo import grpo as grpo_cmd
    from thinkrl.cli.kto import kto_cmd
    from thinkrl.cli.ppo import ppo as ppo_cmd
    from thinkrl.cli.prime import prime as prime_cmd
    from thinkrl.cli.star import star as star_cmd
    from thinkrl.cli.vapo import vapo as vapo_cmd

    app.command(name="grpo", cls=GRPOCommand)(grpo_cmd)
    app.command(name="ppo", cls=UmbrellaHelpCommand)(ppo_cmd)
    app.command(name="dapo", cls=UmbrellaHelpCommand)(dapo_cmd)
    app.command(name="vapo", cls=UmbrellaHelpCommand)(vapo_cmd)
    app.command(name="prime", cls=UmbrellaHelpCommand)(prime_cmd)
    app.command(name="dr-grpo", cls=UmbrellaHelpCommand)(dr_grpo_cmd)
    app.command(name="star", cls=UmbrellaHelpCommand)(star_cmd)
    app.command(name="kto", cls=UmbrellaHelpCommand)(kto_cmd)

    @app.command(cls=UmbrellaHelpCommand)
    def reward(
        model: Annotated[str, Option("--model", "-m", help="Base model name or path")],
        dataset: Annotated[str, Option("--dataset", "-d", help="Preference dataset name or path")],
        prompt_column: Annotated[str, Option("--prompt-column", "-pc", help="Column name for prompts")] = "prompt",
        chosen_column: Annotated[str, Option("--chosen-column", help="Column name for the preferred response")] = "chosen",
        rejected_column: Annotated[
            str, Option("--rejected-column", help="Column name for the dispreferred response")
        ] = "rejected",
        source: Annotated[str, Option("--source", "-s", help="Dataset source: 'hf', 'local', 'json', 'csv'")] = "hf",
        dataset_split: Annotated[str, Option("--dataset-split", help="Dataset split to load")] = "train",
        dataset_config: Annotated[str | None, Option("--dataset-config", help="Dataset config name")] = None,
        max_samples: Annotated[int | None, Option("--max-samples", help="Max samples to load")] = None,
        max_length: Annotated[int, Option("--max-length", help="Max sequence length")] = 512,
        output_dir: Annotated[Path, Option("--output-dir", "-o", help="Output directory")] = Path("./reward_output"),
        learning_rate: Annotated[float, Option("--learning-rate", "--lr", help="Learning rate")] = 1e-5,
        margin: Annotated[float, Option("--margin", help="Margin for the pairwise ranking loss")] = 0.0,
        num_train_epochs: Annotated[
            int, Option("--num-train-epochs", "--epochs", help="Number of training epochs")
        ] = 1,
        per_device_train_batch_size: Annotated[int, Option("--batch-size", "-b", help="Per-device batch size")] = 4,
        gradient_accumulation_steps: Annotated[
            int, Option("--gradient-accumulation-steps", "--gas", help="Gradient accumulation steps")
        ] = 1,
        lora_r: Annotated[int | None, Option("--lora-r", help="LoRA rank (enables LoRA if set)")] = None,
        precision: Annotated[str | None, Option("--precision", help=PRECISION_HELP)] = None,
        bf16: Annotated[bool | None, Option("--bf16/--no-bf16", hidden=True)] = None,
        fp16: Annotated[bool | None, Option("--fp16/--no-fp16", hidden=True)] = None,
        trust_remote_code: Annotated[bool, Option("--trust-remote-code/--no-trust-remote-code")] = False,
        dry_run: Annotated[bool, Option("--dry-run", help="Initialize and validate, but do not train")] = False,
    ):
        """
        Train a Reward Model.

        Train a reward model on (chosen, rejected) preference pairs with the
        standard Bradley-Terry pairwise loss.

        Example:
            thinkrl reward --model meta-llama/Llama-3.1-8B --dataset Anthropic/hh-rlhf
        """
        resolved_precision, use_bf16, use_fp16 = resolve_precision(precision=precision, bf16=bf16, fp16=fp16)

        typer.echo("=" * 60)
        typer.echo("ThinkRL Reward Model Training")
        typer.echo("=" * 60)
        typer.echo(f"Model: {model}")
        typer.echo(f"Dataset: {dataset} (source={source}, split={dataset_split})")
        typer.echo(f"Output: {output_dir}")
        typer.echo(f"Learning rate: {learning_rate}")
        typer.echo(f"Epochs: {num_train_epochs}")
        typer.echo(f"Batch size: {per_device_train_batch_size}")
        typer.echo(f"LoRA rank: {lora_r if lora_r else 'Disabled'}")
        typer.echo(f"Precision: {resolved_precision}")
        typer.echo()

        from transformers import AutoTokenizer

        from thinkrl.data.datasets import PreferenceDataset
        from thinkrl.models.loader import get_model
        from thinkrl.training.rm_trainer import RMConfig, RMTrainer

        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        typer.echo(f"Loading dataset: {dataset}")
        train_dataset = PreferenceDataset(
            dataset_name_or_path=dataset,
            tokenizer=tokenizer,
            prompt_column=prompt_column,
            chosen_column=chosen_column,
            rejected_column=rejected_column,
            source=source,
            split=dataset_split,
            dataset_config=dataset_config,
            max_length=max_length,
            max_samples=max_samples,
        )

        typer.echo("Loading reward model...")
        # Full-parameter FP16 training keeps master weights in FP32 for AMP + GradScaler.
        model_inst = get_model(
            model,
            model_type="reward",
            bf16=use_bf16,
            fp16=use_fp16 if lora_r else False,
            lora_rank=lora_r or 0,
            trust_remote_code=trust_remote_code,
        )

        trainer = RMTrainer(
            model=model_inst,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            args=RMConfig(
                learning_rate=learning_rate,
                margin=margin,
                num_train_epochs=num_train_epochs,
                per_device_train_batch_size=per_device_train_batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                output_dir=str(output_dir),
                precision=resolved_precision,
            ),
        )

        if dry_run:
            typer.echo("Dry run: exiting before training.")
            raise typer.Exit(0)

        typer.echo("Starting training loop...")
        trainer.train()
        trainer.save_model()
        typer.echo("Training complete.")

    @app.command(cls=UmbrellaHelpCommand)
    def orpo(
        model: Annotated[str, Option("--model", "-m", help="Model name or path")],
        dataset: Annotated[str, Option("--dataset", "-d", help="Preference dataset name or path")],
        output_dir: Annotated[Path, Option("--output-dir", "-o", help="Output directory")] = Path("./orpo_output"),
        beta: Annotated[float, Option("--beta", help="ORPO beta parameter (odds ratio weight)")] = 0.1,
        learning_rate: Annotated[float, Option("--learning-rate", "--lr", help="Learning rate")] = 1e-5,
        num_train_epochs: Annotated[
            int, Option("--num-train-epochs", "--epochs", help="Number of training epochs")
        ] = 1,
        per_device_train_batch_size: Annotated[int, Option("--batch-size", "-b", help="Per-device batch size")] = 4,
        lora_r: Annotated[int | None, Option("--lora-r", help="LoRA rank (enables LoRA if set)")] = None,
        bf16: Annotated[bool, Option("--bf16/--no-bf16", help="Use bfloat16 precision")] = True,
    ):
        """
        Odds Ratio Preference Optimization (ORPO).

        No reference model needed - combines SFT and preference optimization.

        Example:
            thinkrl orpo --model meta-llama/Llama-3.1-8B --dataset argilla/dpo-mix-7k
        """
        typer.echo("=" * 60)
        typer.echo("ThinkRL Odds Ratio Preference Optimization (ORPO)")
        typer.echo("=" * 60)
        typer.echo(f"Model: {model}")
        typer.echo(f"Dataset: {dataset}")
        typer.echo(f"Output: {output_dir}")
        typer.echo(f"Beta: {beta}")
        typer.echo(f"Learning rate: {learning_rate}")
        typer.echo(f"Epochs: {num_train_epochs}")
        typer.echo(f"Batch size: {per_device_train_batch_size}")
        typer.echo(f"LoRA rank: {lora_r if lora_r else 'Disabled'}")
        typer.echo(f"BF16: {bf16}")
        typer.echo()

        _not_implemented("orpo", 76)

    @app.command(cls=UmbrellaHelpCommand)
    def reinforce_pp(
        # -- Core
        model: Annotated[str, Option("--model", "-m", help="Model name or path", rich_help_panel=CORE_PANEL)],
        dataset: Annotated[
            str, Option("--dataset", "-d", help="Prompt dataset name or path", rich_help_panel=CORE_PANEL)
        ],
        reward_fn: Annotated[
            str | None,
            Option("--reward-fn", help="Path to reward function (module.py:func_name)", rich_help_panel=CORE_PANEL),
        ] = None,
        remote_rm_url: Annotated[
            str | None, Option("--remote-rm-url", help=REMOTE_RM_HELP, rich_help_panel=CORE_PANEL)
        ] = None,
        # -- Model
        ref_model: Annotated[
            str | None,
            Option("--ref-model", "-r", help="Reference model name or path (required)", rich_help_panel=MODEL_PANEL),
        ] = None,
        precision: Annotated[
            str | None, Option("--precision", help=PRECISION_HELP, rich_help_panel=MODEL_PANEL)
        ] = None,
        bf16: Annotated[bool | None, Option("--bf16/--no-bf16", hidden=True)] = None,
        fp16: Annotated[bool | None, Option("--fp16/--no-fp16", hidden=True)] = None,
        trust_remote_code: Annotated[
            bool,
            Option(
                "--trust-remote-code/--no-trust-remote-code",
                help="Allow executing custom model code",
                rich_help_panel=MODEL_PANEL,
            ),
        ] = False,
        # -- Data
        source: Annotated[
            str,
            Option(
                "--source",
                "-s",
                help="Dataset source: 'hf' (HuggingFace), 'local', 'json', 'csv'",
                rich_help_panel=DATA_PANEL,
            ),
        ] = "hf",
        dataset_config: Annotated[
            str | None,
            Option("--dataset-config", help="Dataset config name (e.g., 'main' for gsm8k)", rich_help_panel=DATA_PANEL),
        ] = None,
        dataset_split: Annotated[
            str, Option("--dataset-split", help="Dataset split to load", rich_help_panel=DATA_PANEL)
        ] = "train",
        prompt_column: Annotated[
            str, Option("--prompt-column", "-pc", help="Column name for prompts", rich_help_panel=DATA_PANEL)
        ] = "prompt",
        target_column: Annotated[
            str, Option("--target-column", help="Column name for target answers", rich_help_panel=DATA_PANEL)
        ] = "answer",
        max_samples: Annotated[
            int | None,
            Option("--max-samples", help="Maximum number of samples to load from dataset", rich_help_panel=DATA_PANEL),
        ] = None,
        max_length: Annotated[
            int, Option("--max-length", help="Maximum sequence length", rich_help_panel=DATA_PANEL)
        ] = 512,
        system_prompt: Annotated[
            str | None, Option("--system-prompt", help=SYSTEM_PROMPT_HELP, rich_help_panel=DATA_PANEL)
        ] = None,
        chat_template: Annotated[
            bool,
            Option(
                "--chat-template/--no-chat-template",
                help="Render prompts with the tokenizer's chat template (instruct models).",
                rich_help_panel=DATA_PANEL,
            ),
        ] = True,
        seed: Annotated[
            int, Option("--seed", help="Random seed for reproducibility", rich_help_panel=DATA_PANEL)
        ] = 42,
        # -- REINFORCE++
        mode: Annotated[
            str,
            Option("--mode", help="Mode: 'general' (k=1) or 'baseline' (k>1)", rich_help_panel=REINFORCE_PP_PANEL),
        ] = "baseline",
        group_size: Annotated[
            int,
            Option("--group-size", "-g", help="Group size (for baseline mode)", rich_help_panel=REINFORCE_PP_PANEL),
        ] = 4,
        clip_epsilon: Annotated[
            float,
            Option("--clip-epsilon", "--clip-range", help="PPO clipping range", rich_help_panel=REINFORCE_PP_PANEL),
        ] = 0.2,
        entropy_coeff: Annotated[
            float, Option("--entropy-coeff", help="Entropy coefficient", rich_help_panel=REINFORCE_PP_PANEL)
        ] = 0.01,
        kl_loss_coeff: Annotated[
            float,
            Option(
                "--kl-coeff",
                help="KL coefficient (beta in general mode, k2 loss weight in baseline mode)",
                rich_help_panel=REINFORCE_PP_PANEL,
            ),
        ] = 0.1,
        updates_per_rollout: Annotated[
            int,
            Option(
                "--updates-per-rollout",
                help="Optimisation passes over each batch of rollouts",
                rich_help_panel=REINFORCE_PP_PANEL,
            ),
        ] = 1,
        num_train_epochs: Annotated[
            int,
            Option(
                "--num-train-epochs",
                "--epochs",
                help="Passes over the prompt dataset",
                rich_help_panel=REINFORCE_PP_PANEL,
            ),
        ] = 1,
        max_steps: Annotated[
            int | None,
            Option(
                "--max-steps",
                help="Stop after N training steps (overrides --epochs)",
                rich_help_panel=REINFORCE_PP_PANEL,
            ),
        ] = None,
        # -- Generation
        max_new_tokens: Annotated[
            int, Option("--max-new-tokens", help="Generation budget per completion", rich_help_panel=GENERATION_PANEL)
        ] = 256,
        # -- Optimization
        learning_rate: Annotated[
            float, Option("--learning-rate", "--lr", help="Learning rate", rich_help_panel=OPTIMIZATION_PANEL)
        ] = 1e-6,
        per_device_train_batch_size: Annotated[
            int, Option("--batch-size", "-b", help="Per-device batch size", rich_help_panel=OPTIMIZATION_PANEL)
        ] = 4,
        grad_accum: Annotated[
            int,
            Option("--grad-accum", "-ga", help="Gradient accumulation steps", rich_help_panel=OPTIMIZATION_PANEL),
        ] = 1,
        # -- Memory
        lora_r: Annotated[
            int | None, Option("--lora-r", help="LoRA rank (enables LoRA if set)", rich_help_panel=MEMORY_PANEL)
        ] = None,
        lora_alpha: Annotated[
            int, Option("--lora-alpha", help="LoRA alpha scaling", rich_help_panel=MEMORY_PANEL)
        ] = 16,
        lora_init: Annotated[
            str, Option("--lora-init", help=LORA_INIT_HELP, rich_help_panel=MEMORY_PANEL)
        ] = "default",
        load_in_4bit: Annotated[
            bool,
            Option(
                "--load-in-4bit/--no-load-in-4bit",
                help="Load policy model in 4-bit (QLoRA)",
                rich_help_panel=MEMORY_PANEL,
            ),
        ] = False,
        use_flash_attention: Annotated[
            bool, Option("--flash-attn/--no-flash-attn", help="Use Flash Attention 2", rich_help_panel=MEMORY_PANEL)
        ] = False,
        gradient_checkpointing: Annotated[
            bool,
            Option(
                "--gradient-checkpointing/--no-gradient-checkpointing",
                help="Enable gradient checkpointing to save memory",
                rich_help_panel=MEMORY_PANEL,
            ),
        ] = False,
        deepspeed: Annotated[
            str | None,
            Option("--deepspeed", help="Path to DeepSpeed configuration file", rich_help_panel=MEMORY_PANEL),
        ] = None,
        # -- vLLM
        use_vllm: Annotated[
            bool, Option("--use-vllm/--no-use-vllm", help="Use vLLM for generation", rich_help_panel=VLLM_PANEL)
        ] = False,
        vllm_url: Annotated[
            str,
            Option(
                "--vllm-url",
                help="Address of the vLLM worker started with 'thinkrl-vllm-worker'",
                rich_help_panel=VLLM_PANEL,
            ),
        ] = "http://localhost:8000",
        vllm_group_port: Annotated[
            int, Option("--vllm-group-port", help="NCCL group port for VLLM sync", rich_help_panel=VLLM_PANEL)
        ] = 51216,
        vllm_sync_world_size: Annotated[
            int,
            Option(
                "--vllm-sync-world-size",
                help="Processes participating in the vLLM weight sync",
                rich_help_panel=VLLM_PANEL,
            ),
        ] = 2,
        # -- Logging
        logging_backend: Annotated[
            str,
            Option(
                "--logging-backend",
                help="Logging backend: 'tensorboard', 'wandb', or 'none'",
                rich_help_panel=LOGGING_PANEL,
            ),
        ] = "tensorboard",
        wandb_project: Annotated[
            str, Option("--wandb-project", help="WandB project name (if using wandb)", rich_help_panel=LOGGING_PANEL)
        ] = "thinkrl-reinforce-pp",
        inspect_every: Annotated[
            int,
            Option(
                "--inspect-every",
                help="Print sample prompts, completions and rewards every N steps",
                rich_help_panel=LOGGING_PANEL,
            ),
        ] = 0,
        # -- Checkpointing
        output_dir: Annotated[
            Path, Option("--output-dir", "-o", help="Output directory", rich_help_panel=CHECKPOINTING_PANEL)
        ] = Path("./reinforce_pp_output"),
        save_every: Annotated[
            int,
            Option(
                "--save-every",
                help="Write a checkpoint to OUTPUT_DIR/checkpoints every N steps (0: final only)",
                rich_help_panel=CHECKPOINTING_PANEL,
            ),
        ] = 0,
        max_checkpoints: Annotated[
            int,
            Option(
                "--max-checkpoints",
                help="Checkpoints kept before the oldest rotates out",
                rich_help_panel=CHECKPOINTING_PANEL,
            ),
        ] = 5,
        # -- Evaluation
        eval_split: Annotated[
            str | None,
            Option(
                "--eval-split",
                help="Held-out split of the same dataset, scored with the same reward",
                rich_help_panel=EVALUATION_PANEL,
            ),
        ] = None,
        eval_every: Annotated[
            int, Option("--eval-every", help="Evaluate on --eval-split every N steps", rich_help_panel=EVALUATION_PANEL)
        ] = 0,
        eval_max_samples: Annotated[
            int | None,
            Option(
                "--eval-max-samples",
                help="Maximum number of held-out samples to evaluate",
                rich_help_panel=EVALUATION_PANEL,
            ),
        ] = None,
        # -- Misc
        dry_run: Annotated[
            bool, Option("--dry-run", help="Initialize and validate, but do not train", rich_help_panel=MISC_PANEL)
        ] = False,
    ):
        """
        REINFORCE++ Policy Optimization.

        Critic-free RL algorithm with global advantage normalization.
        Can run in 'general' mode (standard PPO-like reward) or 'baseline' mode (group relative).

        Example:
            thinkrl reinforce-pp \\
                --model Qwen/Qwen2.5-0.5B-Instruct --dataset openai/gsm8k --reward-fn examples/rewards/reward_config.py:reward_fn \\
                --ref-model Qwen/Qwen2.5-0.5B-Instruct \\
                --dataset-config main --prompt-column question \\
                --mode baseline --group-size 4
        """
        typer.echo("=" * 60)
        typer.echo("ThinkRL REINFORCE++")
        typer.echo("=" * 60)

        if mode not in ("baseline", "general"):
            typer.echo(f"Error: --mode={mode!r} must be 'baseline' or 'general'.", err=True)
            raise typer.Exit(1)

        known_backends = ("tensorboard", "wandb", "none")
        if logging_backend not in known_backends:
            typer.echo(f"Error: --logging-backend={logging_backend!r} is not one of {known_backends}.", err=True)
            raise typer.Exit(1)

        if updates_per_rollout < 1:
            typer.echo(f"Error: --updates-per-rollout must be at least 1, got {updates_per_rollout}.", err=True)
            raise typer.Exit(1)

        if max_steps is not None and max_steps < 1:
            typer.echo(f"Error: --max-steps must be at least 1, got {max_steps}.", err=True)
            raise typer.Exit(1)

        if eval_every > 0 and not eval_split:
            typer.echo("Error: --eval-every needs --eval-split to say what to evaluate on.", err=True)
            raise typer.Exit(1)
        if eval_split and eval_every <= 0:
            typer.echo("Error: --eval-split needs --eval-every N to say how often to evaluate.", err=True)
            raise typer.Exit(1)

        # The fallback here was a reward equal to the completion's character length, and it
        # took (prompts, completions) only, so any dataset with a target column made the
        # trainer's targets= keyword crash it on the first step.
        require_one_reward_source(reward_fn=reward_fn, remote_rm_url=remote_rm_url)

        if not ref_model:
            # Checked after the policy model had loaded, and raised as typer.Exit(message),
            # which only exited non-zero because click passes the message to sys.exit.
            typer.echo("Error: a reference model is required (`--ref-model`).", err=True)
            raise typer.Exit(1)

        resolved_precision, use_bf16, use_fp16 = resolve_precision(precision=precision, bf16=bf16, fp16=fp16)

        from thinkrl.utils import set_seed

        set_seed(seed)
        system_prompt = resolve_system_prompt(system_prompt)
        typer.echo(f"Model: {model}")
        typer.echo(f"Ref Model: {ref_model}")
        typer.echo(f"Dataset: {dataset}")
        typer.echo(f"Dataset Source: {source}")
        typer.echo(f"Output: {output_dir}")
        typer.echo(f"DeepSpeed: {deepspeed}")
        typer.echo(f"Mode: {mode}")
        typer.echo(f"Group Size: {group_size}")
        typer.echo(f"Learning rate: {learning_rate}")
        typer.echo(f"Clip Epsilon: {clip_epsilon}")
        typer.echo(f"LoRA Rank: {lora_r} (alpha={lora_alpha}, init={lora_init})" if lora_r else "LoRA: Disabled")
        typer.echo(f"Entropy Coeff: {entropy_coeff}")
        typer.echo(f"KL Coeff: {kl_loss_coeff}")
        typer.echo(f"Epochs: {num_train_epochs}" + (f" (capped at {max_steps} steps)" if max_steps else ""))
        typer.echo(f"Updates per rollout: {updates_per_rollout}")
        typer.echo(f"Max new tokens: {max_new_tokens}")
        typer.echo(f"Batch size: {per_device_train_batch_size} (grad_accum={grad_accum})")
        typer.echo(f"Precision: {resolved_precision}")
        typer.echo(f"VLLM Enabled: {use_vllm}")
        typer.echo(f"Logging Backend: {logging_backend}")
        typer.echo(f"Max Length: {max_length}")
        typer.echo(f"Max Samples: {max_samples if max_samples else 'All'}")
        typer.echo(f"System Prompt: {system_prompt}")
        typer.echo()

        # Load reward before models so a typo in --reward-fn fails immediately.
        reward_func_callable = build_reward(reward_fn, remote_rm_url)

        # Custom imports inside command to avoid circular deps / startup costs
        import torch
        from transformers import AutoTokenizer, GenerationConfig

        from thinkrl.algorithms.reinforce_pp import REINFORCEPPConfig
        from thinkrl.data.datasets import RLHFDataset
        from thinkrl.models.loader import get_model
        from thinkrl.training.reinforce_pp_trainer import ReinforcePPTrainer
        from thinkrl.utils.distributed_util import get_local_rank, init_distributed

        # 0. Initialize Distributed if needed
        init_distributed()
        local_rank = get_local_rank()
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(device)

        # 1. Load Models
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

        ref_model_inst = get_model(
            ref_model,
            model_type="ref",
            bf16=use_bf16,
            fp16=use_fp16,
            trust_remote_code=trust_remote_code,
            use_flash_attention=use_flash_attention,
            device_map={"": local_rank} if torch.cuda.is_available() else None,
        )

        tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left", trust_remote_code=trust_remote_code)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # 2. Load Dataset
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

        # 3. Logging, Config & Trainer
        metric_logger = None
        wandb_started = False
        run_hparams = {
            "model": model,
            "dataset": dataset,
            "mode": mode,
            "learning_rate": learning_rate,
            "batch_size": per_device_train_batch_size,
            "grad_accum": grad_accum,
            "lora_r": lora_r,
            "epochs": num_train_epochs,
            "updates_per_rollout": updates_per_rollout,
            "group_size": group_size,
            "max_new_tokens": max_new_tokens,
            "precision": resolved_precision,
        }
        if logging_backend == "wandb" and local_rank == 0:
            try:
                import wandb

                wandb.init(project=wandb_project, config=run_hparams)
                wandb_started = True
                typer.echo(f"W&B initialized: project={wandb_project}")
            except ImportError:
                typer.echo("Error: wandb not installed. Run 'pip install wandb'.")
        elif logging_backend == "tensorboard" and local_rank == 0:
            try:
                from thinkrl.logging.tensorboard import TensorBoardLogger

                metric_logger = TensorBoardLogger(log_dir=f"{output_dir}/tensorboard")
                metric_logger.log_hyperparams(run_hparams)
                typer.echo(f"TensorBoard logging to {output_dir}/tensorboard")
            except ImportError:
                typer.echo("Warning: tensorboard not installed, metrics will not be logged. pip install tensorboard")

        num_return_sequences = group_size if mode == "baseline" else 1
        pad_id = tokenizer.pad_token_id if isinstance(tokenizer.pad_token_id, int) else None
        eos_id = tokenizer.eos_token_id if isinstance(tokenizer.eos_token_id, (int, list)) else None
        trainer = ReinforcePPTrainer(
            model=policy_model,
            ref_model=ref_model_inst,
            tokenizer=tokenizer,
            dataset=train_dataset,
            reward_fn=reward_func_callable,
            config=REINFORCEPPConfig(
                learning_rate=learning_rate,
                batch_size=per_device_train_batch_size,
                mode=mode,
                group_size=group_size,
                clip_epsilon=clip_epsilon,
                entropy_coeff=entropy_coeff,
                beta=kl_loss_coeff,
                kl_loss_coeff=kl_loss_coeff,
                n_epochs=updates_per_rollout,
                deepspeed=deepspeed,
                gradient_accumulation_steps=grad_accum,
            ),
            generation_config=GenerationConfig(
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=1.0,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                num_return_sequences=num_return_sequences,
            ),
            vllm_group_port=vllm_group_port,
            vllm_url=vllm_url,
            vllm_sync_world_size=vllm_sync_world_size,
            use_vllm=use_vllm,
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

        # 4. Train
        typer.echo("Starting training...")
        per_device_train_batch_size = int(per_device_train_batch_size)
        dataset_len = int(len(train_dataset))
        total_steps = (
            max_steps if max_steps is not None else (dataset_len // per_device_train_batch_size) * num_train_epochs
        )
        if total_steps == 0:
            # Fewer prompts than one batch used to train for zero steps, save the untouched
            # model and report success.
            typer.echo(
                f"Error: {dataset_len} prompts at batch size {per_device_train_batch_size} "
                f"for {num_train_epochs} epoch(s) gives 0 training steps.",
                err=True,
            )
            raise typer.Exit(1)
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

        # 5. Save
        if output_dir and local_rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
            policy_model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            typer.echo(f"Saved model to {output_dir}")

    def _check_typer():
        """Check if typer is available."""
        if not TYPER_AVAILABLE:
            logger.error("Error: typer is required for CLI. Install with: pip install typer")
            sys.exit(1)

    @app.callback()
    def callback(
        version: Annotated[
            bool,
            Option("--version", "-V", help="Show the version and exit", callback=_version_callback, is_eager=True),
        ] = False,
    ):
        """ThinkRL: RLHF Training Framework for Reasoning Models"""

else:
    # Fallback when typer is not available
    app = None

    def _train_fallback():
        sys.exit("Train command requires typer. Install with: pip install typer")

    def _generate_fallback():
        sys.exit("Generate command requires typer. Install with: pip install typer")


def main():
    """Main entry point."""
    if TYPER_AVAILABLE:
        app()
    else:
        sys.exit("ThinkRL CLI requires typer. Install with: pip install typer")


def reinforce_pp_entry():
    """Entry point for standalone 'reinforce-pp' command."""
    if not TYPER_AVAILABLE:
        sys.exit("ThinkRL CLI requires typer. Install with: pip install typer")

    if len(sys.argv) > 1 and sys.argv[1] == "reinforce-pp":
        pass
    else:
        sys.argv.insert(1, "reinforce-pp")
    app()


if __name__ == "__main__":
    main()
