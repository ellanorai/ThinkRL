"""Run python examples/colab/benchmark_ipo.py with ThinkRL installed or on PYTHONPATH."""

import argparse
import copy
import gc
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import re
import unicodedata

from benchmark_dr_grpo import train_dr_grpo
from huggingface_hub import hf_hub_download
from lm_eval import simple_evaluate, tasks
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from thinkrl.algorithms.ipo import IPOConfig
from thinkrl.training.dpo_trainer import DPOTrainerConfig
from thinkrl.training.ipo_trainer import IPOTrainer


MODEL = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DATA_REVISION = "218ec52e09a7e7462a5400043bb9a69a41d06b76"
SEED = 42


def load_task(manager):
    # Use the harness's HellaSwag processing and metrics on pinned split files.
    files = {
        split: hf_hub_download(
            "Rowan/hellaswag",
            f"data/{split}-00000-of-00001.parquet",
            repo_type="dataset",
            revision=DATA_REVISION,
        )
        for split in ("train", "validation")
    }
    return manager.load_config(
        {
            "task": "hellaswag",
            "dataset_path": "parquet",
            "dataset_kwargs": {"data_files": files},
        }
    )["hellaswag"]


def normalized(text):
    return re.sub(r"[^\w]+", "", unicodedata.normalize("NFKC", text).casefold())


def make_pairs(task, tokenizer, count, validation):
    """Select one incorrect ending for each correct ending. Keep complete answers."""
    rng = random.Random(SEED)
    rows = task.training_docs()
    blocked = {key: {normalized(v) for v in validation[key] if v} for key in ("query", "ctx", "source_id")}
    pairs = []
    selected = []
    for i in rng.sample(range(len(rows)), len(rows)):
        row = rows[i]
        if any(row[key] and normalized(row[key]) in values for key, values in blocked.items()):
            continue
        prompt = tokenizer.encode(row["query"], add_special_tokens=False)
        gold = int(row["label"])
        chosen = row["choices"][gold]
        alternatives = [text for text in row["choices"] if text and text != chosen]
        if not prompt or not chosen or not alternatives:
            continue
        pair = {"prompt_length": len(prompt)}
        for side, text in (("chosen", chosen), ("rejected", rng.choice(alternatives))):
            ids = prompt + tokenizer.encode(" " + text, add_special_tokens=False)
            pair[side + "_input_ids"] = ids
            pair[side + "_attention_mask"] = [1] * len(ids)
        if max(len(pair[k + "_input_ids"]) for k in ("chosen", "rejected")) > 256:
            continue
        selected.append(i)
        pairs.append(pair)
        if len(pairs) == count:
            subset = rows.select(selected)
            overlaps = {
                key: len(values.intersection(normalized(v) for v in subset[key] if v))
                for key, values in blocked.items()
            }
            if any(overlaps.values()):
                raise RuntimeError(f"Training and validation overlap: {overlaps}")
            print("Validation overlap", overlaps, flush=True)
            return pairs, {"training_rows": selected, "validation_overlap": overlaps}
    raise ValueError(f"Only {len(pairs)} usable training pairs")


def evaluate(model, tokenizer, manager, task, indices):
    lm = HFLM(pretrained=model.eval(), tokenizer=tokenizer, batch_size=4 if model.device.type == "cuda" else 1)
    result = simple_evaluate(
        model=lm,
        tasks=[task],
        task_manager=manager,
        num_fewshot=0,
        samples={"hellaswag": indices},
        log_samples=True,
        bootstrap_iters=0,
        random_seed=SEED,
        numpy_random_seed=SEED,
        torch_random_seed=SEED,
        fewshot_random_seed=SEED,
    )
    samples = result["samples"]["hellaswag"]
    if [s["doc_id"] for s in samples] != indices:
        raise RuntimeError("The harness evaluated different validation rows")
    scores = result["results"]["hellaswag"]
    return {
        "acc": float(scores["acc,none"]),
        "acc_norm": float(scores["acc_norm,none"]),
        "hashes": [s["doc_hash"] for s in samples],
    }


def train_ipo(policy, tokenizer, pairs, device):
    reference = copy.deepcopy(policy).eval().requires_grad_(False)
    config = IPOConfig(learning_rate=2e-6, tau=0.1, length_normalization=True, gradient_accumulation_steps=4)
    trainer = IPOTrainer(
        model=policy,
        ref_model=reference,
        config=config,
        tokenizer=tokenizer,
        train_dataset=pairs,
        args=DPOTrainerConfig(per_device_train_batch_size=1, num_train_epochs=1),
        device=device,
        optimizer=torch.optim.AdamW(policy.parameters(), lr=config.learning_rate, foreach=False, weight_decay=0),
    )
    metrics = trainer.train()
    return {**vars(config), "last_loss": metrics["loss"], "batches": trainer.global_step}


def run(output, train_pairs, eval_size, algorithm):
    if min(train_pairs, eval_size) < 1:
        raise ValueError("Sample counts must be positive")
    output.mkdir(parents=True, exist_ok=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(SEED)
    task_dir = Path(tasks.__file__).parent / "hellaswag"
    manager = TaskManager(include_defaults=False, include_path=str(task_dir))
    task = load_task(manager)
    validation = task.validation_docs()
    indices = sorted(random.Random(SEED).sample(range(len(validation)), eval_size))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    policy = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float32).to(device)
    policy.config.use_cache = False
    report = {
        "model": MODEL,
        "revision": REVISION,
        "dataset_revision": DATA_REVISION,
        "task": "hellaswag",
        "shots": 0,
        "validation_rows": indices,
        "seed": SEED,
        "train_pairs": train_pairs,
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "versions": {p: version(p) for p in ("lm_eval", "torch", "transformers", "datasets")},
    }

    pairs, report["split_audit"] = make_pairs(task, tokenizer, train_pairs, validation)
    report["thinkrl_revision"] = os.environ.get("THINKRL_REVISION")
    print("1. Evaluate the base model", flush=True)
    base = evaluate(policy, tokenizer, manager, task, indices)
    report["base"] = base
    (output / "base.json").write_text(json.dumps(report, indent=2))
    del policy
    methods = {"ipo": train_ipo, "dr_grpo": train_dr_grpo}
    for name in methods if algorithm == "both" else [algorithm]:
        print(f"Train {name} from the original base weights", flush=True)
        set_seed(SEED)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        policy = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float32).to(device)
        policy.config.use_cache = False
        before = policy.get_input_embeddings().weight.detach().clone()
        settings = methods[name](policy, tokenizer, pairs, device)
        if not math.isfinite(settings["last_loss"]) or torch.equal(before, policy.get_input_embeddings().weight):
            raise RuntimeError(f"{name} failed the loss or embedding update check")
        if not all(torch.isfinite(p).all().item() for p in policy.parameters()):
            raise RuntimeError("The trained weights contain invalid values")
        checkpoint = output / name / "checkpoint"
        policy.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        del before, policy
        gc.collect()
        if device == "cuda":
            settings["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 1024**2)
            torch.cuda.empty_cache()

        print(f"Evaluate the saved {name} checkpoint", flush=True)
        trained = AutoModelForCausalLM.from_pretrained(checkpoint).to(device)
        after = evaluate(trained, tokenizer, manager, task, indices)
        del trained
        if base["hashes"] != after["hashes"]:
            raise RuntimeError("The validation data changed")
        changes = {key: 100 * (after[key] - base[key]) for key in ("acc", "acc_norm")}
        report[name] = {"settings": settings, "trained": after, "change_percentage_points": changes}
        (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        for key, change in changes.items():
            print(
                f"{key}    base {base[key]:.2%}    {name} {after[key]:.2%}    change {change:+.2f} percentage points"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("thinkrl_run"))
    parser.add_argument("--train-pairs", type=int, default=128)
    parser.add_argument("--eval-size", type=int, default=100)
    parser.add_argument("--algorithm", choices=["ipo", "dr_grpo", "both"], default="both")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    if args.require_cuda and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    run(args.output, args.train_pairs, args.eval_size, args.algorithm)
