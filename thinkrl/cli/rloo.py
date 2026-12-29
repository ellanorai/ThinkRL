"""Train a causal language model with RLOO."""

from pathlib import Path
from typing import Annotated

import torch
import typer
from typer import Option


def rloo(
    model: Annotated[str, Option("--model", "-m")],
    dataset: Annotated[str, Option("--dataset", "-d")],
    reward_fn: Annotated[
        Path, Option("--reward-fn", exists=True, dir_okay=False, help="Trusted file defining reward_fn")
    ],
    target_column: Annotated[str, Option("--target-column")] = "answer",
    steps: Annotated[int, Option("--steps", min=1)] = 100,
    lora_r: Annotated[int, Option("--lora-r", min=0, help="Policy LoRA rank (0 disables LoRA)")] = 0,
    max_new_tokens: Annotated[int, Option("--max-new-tokens", min=1)] = 128,
    num_samples: Annotated[int, Option("--num-samples", "--group-size", min=2)] = 4,
    kl_coeff: Annotated[float, Option("--kl-coeff", min=0)] = 0.05,
    ref_model: Annotated[str | None, Option("--ref-model")] = None,
    prompt_column: Annotated[str, Option("--prompt-column")] = "prompt",
    split: Annotated[str, Option("--dataset-split")] = "train",
    dataset_config: Annotated[str | None, Option("--dataset-config")] = None,
    source: Annotated[str, Option("--source")] = "hf",
    learning_rate: Annotated[float, Option("--learning-rate", "--lr", min=1e-12)] = 1e-6,
    batch_size: Annotated[int, Option("--batch-size", "-b", min=1)] = 1,
    max_length: Annotated[int, Option("--max-length", min=2)] = 512,
    max_samples: Annotated[int | None, Option("--max-samples", min=1)] = None,
    bf16: Annotated[bool, Option("--bf16/--no-bf16")] = False,
    output_dir: Annotated[Path, Option("--output-dir", "-o")] = Path("./rloo_output"),
    dry_run: Annotated[bool, Option("--dry-run")] = False,
    seed: Annotated[int, Option("--seed")] = 42,
):
    """Train RLOO with a leave-one-out baseline for each prompt."""
    from typing import cast

    from transformers import AutoTokenizer, GenerationConfig, set_seed

    from thinkrl.algorithms.rloo import RLOOConfig
    from thinkrl.cli.reward_callback import load_reward_callback
    from thinkrl.data.datasets import RLHFDataset
    from thinkrl.models.actor import Actor
    from thinkrl.models.loader import get_model
    from thinkrl.training.rloo_trainer import RLOOTrainer

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    data = RLHFDataset(
        dataset,
        tokenizer=tokenizer,
        prompt_column=prompt_column,
        target_column=target_column,
        source=source,
        split=split,
        dataset_config=dataset_config,
        max_samples=max_samples,
        max_length=max_length,
    )
    if not len(data):
        raise typer.BadParameter("No valid training examples. Check the dataset columns.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = get_model(model, model_type="actor", lora_rank=lora_r, bf16=bf16, use_flash_attention=False).to(device)
    reference = (
        get_model(ref_model, model_type="ref", bf16=bf16, use_flash_attention=False).to(device) if ref_model else None
    )
    trainer = RLOOTrainer(
        model=policy,
        tokenizer=tokenizer,
        device=device,
        dataset=data,
        reward_fn=load_reward_callback(reward_fn),
        ref_model=reference,
        config=RLOOConfig(learning_rate=learning_rate, num_samples=num_samples, kl_coeff=kl_coeff),
        generation_config=GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_k=0,
            num_return_sequences=num_samples,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        ),
    )
    if dry_run:
        typer.echo("Dry run complete.")
        return
    trainer.train(steps=steps, batch_size=batch_size)
    cast(Actor, policy).save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    typer.echo(f"Saved RLOO checkpoint to {output_dir}")


if __name__ == "__main__":
    typer.run(rloo)
