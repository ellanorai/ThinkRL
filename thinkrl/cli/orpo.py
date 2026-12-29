"""Train a causal language model with ORPO."""

from pathlib import Path
from typing import Annotated

import torch
import typer
from typer import Option


def orpo(
    model: Annotated[str, Option("--model", "-m")],
    dataset: Annotated[str, Option("--dataset", "-d")],
    chosen_column: Annotated[str, Option("--chosen-column")] = "chosen",
    rejected_column: Annotated[str, Option("--rejected-column")] = "rejected",
    beta: Annotated[float, Option("--beta", "--lambda", min=0)] = 0.1,
    epochs: Annotated[int, Option("--num-train-epochs", "--epochs", min=1)] = 1,
    grad_accum: Annotated[int, Option("--grad-accum", min=1)] = 1,
    lora_r: Annotated[int, Option("--lora-r", min=0)] = 0,
    prompt_column: Annotated[str, Option("--prompt-column")] = "prompt",
    split: Annotated[str, Option("--dataset-split")] = "train",
    dataset_config: Annotated[str | None, Option("--dataset-config")] = None,
    source: Annotated[str, Option("--source")] = "hf",
    learning_rate: Annotated[float, Option("--learning-rate", "--lr", min=1e-12)] = 1e-5,
    batch_size: Annotated[int, Option("--batch-size", "-b", min=1)] = 4,
    max_length: Annotated[int, Option("--max-length", min=2)] = 512,
    max_samples: Annotated[int | None, Option("--max-samples", min=1)] = None,
    bf16: Annotated[bool, Option("--bf16/--no-bf16")] = False,
    output_dir: Annotated[Path, Option("--output-dir", "-o")] = Path("./orpo_output"),
    dry_run: Annotated[bool, Option("--dry-run")] = False,
    seed: Annotated[int, Option("--seed")] = 42,
):
    """Train ORPO on prompt, chosen and rejected text without a reference."""
    from typing import cast

    from transformers import AutoTokenizer, set_seed

    from thinkrl.algorithms.orpo import ORPOConfig
    from thinkrl.data.datasets import PreferenceDataset
    from thinkrl.models.actor import Actor
    from thinkrl.models.loader import get_model
    from thinkrl.training.orpo_trainer import ORPOTrainer

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    data = PreferenceDataset(
        dataset,
        tokenizer=tokenizer,
        prompt_column=prompt_column,
        chosen_column=chosen_column,
        rejected_column=rejected_column,
        source=source,
        split=split,
        dataset_config=dataset_config,
        max_samples=max_samples,
        max_length=max_length,
    )
    if not len(data):
        raise typer.BadParameter("No valid training examples. Check the dataset columns.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = get_model(model, model_type="actor", bf16=bf16, lora_rank=lora_r, use_flash_attention=False).to(device)
    trainer = ORPOTrainer(
        model=policy,
        tokenizer=tokenizer,
        device=device,
        train_dataset=data,
        config=ORPOConfig(
            learning_rate=learning_rate,
            beta=beta,
            n_epochs=epochs,
            batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
        ),
    )
    if dry_run:
        typer.echo("Dry run complete.")
        return
    trainer.train()
    cast(Actor, policy).save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    typer.echo(f"Saved ORPO checkpoint to {output_dir}")


if __name__ == "__main__":
    typer.run(orpo)
