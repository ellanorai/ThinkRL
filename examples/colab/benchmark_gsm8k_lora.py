"""GSM8K LoRA benchmark for Google Colab T4 using lm-eval HFLM."""

import argparse
from decimal import Decimal
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import re
import time
import unicodedata


DATA_REVISION = "740312add88f781978c0658806c59bc2815b9866"
SYSTEM_PROMPT = (
    "You are a helpful math assistant. Solve the problem step by step, "
    "then put the final numeric answer on the last line after #### (for example: #### 42)."
)


def norm_key(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


# Scores use the numeric units printed in GSM8K, including percent points.
GRADER_VERSION = 2
NUMBER = r"(?:[+-]?\$?|\$[+-]?)(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)%?"
END_NUMBER = r"(?![\w%$+-]|[,.]\d)"


def parse_decimal(raw):
    raw = raw.strip().removesuffix(".")
    if not re.fullmatch(NUMBER, raw):
        return None
    return Decimal(raw.replace(",", "").replace("$", "").removesuffix("%"))


def extract_answer(text):
    """Use the last explicit answer. Only unmarked answers use numeric fallback."""
    if "####" in text:
        match = re.match(rf"\s*({NUMBER}){END_NUMBER}", text.rsplit("####", 1)[1])
        return (str(parse_decimal(match[1])), True) if match else (None, False)
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        value = parse_decimal(boxed[-1])
        return (str(value) if value is not None else None), False
    nums = re.findall(rf"(?<![\w.,$+-]){NUMBER}{END_NUMBER}", text)
    return (str(parse_decimal(nums[-1])) if nums else None), False


def grade(response, target, strict=False):
    if strict:
        line = response.strip().split("\n")[-1].strip()
        found = re.fullmatch(rf"####\s*({NUMBER})\.?", line)
        if not found:
            return 0, 0
        return int(parse_decimal(found[1]) == Decimal(target)), 1
    pred, has_format = extract_answer(response)
    return int(pred is not None and Decimal(pred) == Decimal(target)), int(has_format)


def verified_reward(response, target, strict=False, bonus=0.0):
    """Never reward presentation alone. Keep evaluation independent of shaping."""
    correct, formatted = grade(response, target, strict)
    return correct * (1.0 + bonus * formatted), correct, formatted


def update_groups(stats, scores, size):
    for start in range(0, len(scores), size):
        group = scores[start : start + size]
        stats["groups"] += 1
        stats["mixed_groups"] += int(min(group) != max(group))


def gold_answer(row):
    _, sep, ans = row["answer"].rpartition("####")
    if not sep:
        raise ValueError("Missing GSM8K #### answer")
    val = parse_decimal(ans)
    if val is None:
        raise ValueError(f"Could not parse gold answer: {ans!r}")
    return str(val)


def format_prompt(tokenizer, question):
    user_msg = f"Problem: {question}\n\nShow your reasoning clearly and end with: #### <number>"
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"{SYSTEM_PROMPT}\n\n{user_msg}\n\nSolution:"


def select_rows(train, test, train_size, eval_size, seed, *, fresh_test=False):
    held = {norm_key(r["question"]) for r in test}
    pool = {}
    for i, r in enumerate(train):
        pool.setdefault(norm_key(r["question"]), i)
    eligible = [i for q, i in pool.items() if q not in held]
    rng = random.Random(seed)
    # Preserve the original 512/250 draw, including the generator state used for
    # the test split. Smaller runs use a prefix of each random draw.
    standard_train = rng.sample(eligible, min(512, len(eligible)))
    selected = standard_train[:train_size]
    if train_size > len(selected):
        selected = random.Random(seed).sample(eligible, min(train_size, len(eligible)))
    held_out = rng.sample(range(len(test)), min(250 if fresh_test else max(250, eval_size), len(test)))
    if fresh_test:
        # Preserve the old draw exactly. Sampling 250 + eval_size in one call
        # can change the first 250 indices in Python's random.sample.
        seen = {norm_key(test[i]["question"]) for i in held_out}
        candidates = {}
        for index, row in enumerate(test):
            key = norm_key(row["question"])
            if key not in seen:
                candidates.setdefault(key, index)
        held_out = rng.sample(list(candidates.values()), eval_size)
    return {
        "train": selected,
        "test": sorted(held_out[:eval_size]),
        "excluded_overlap_keys": len(held.intersection(pool)),
    }


def summarize(answers, eval_targets, indices, scoring, elapsed, label):
    hits, formatted, char_lens = [], 0, []
    for idx, ans, tgt in zip(indices, answers, eval_targets, strict=True):
        c, f = grade(ans, tgt, scoring == "strict")
        if c:
            hits.append(idx)
        formatted += f
        char_lens.append(len(ans))

    res = {
        "correct": len(hits),
        "total": len(answers),
        "accuracy": len(hits) / len(answers),
        "format_rate": formatted / len(answers),
        "avg_chars": round(sum(char_lens) / len(char_lens), 1),
        "eval_seconds": elapsed,
        "correct_rows": hits,
    }
    print(
        f"[{label} {scoring}] acc={res['accuracy']:.2%} ({res['correct']}/{res['total']}), format={res['format_rate']:.2%}, avg_chars={res['avg_chars']}, time={elapsed}s",
        flush=True,
    )
    return res


def main():
    print("Loading ThinkRL and evaluation libraries...", flush=True)
    from gsm8k_trainers import METHODS, fit

    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=METHODS, default="dr_grpo")
    parser.add_argument("--scoring", choices=["legacy", "strict"], default="strict")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--train-size", type=int, default=512)
    parser.add_argument(
        "--fresh-test", action="store_true", help="Exclude the original 250 test questions for this seed"
    )
    parser.add_argument("--eval-max-new-tokens", type=int, help="Evaluation only. Defaults to --max-new-tokens")
    parser.add_argument("--eval-size", type=int, default=250)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--inspect-every", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--format-bonus", type=float, default=None, help="Optional bonus for correct formatted answers only"
    )
    parser.add_argument("--base-only", action="store_true", help="Evaluate without training")
    parser.add_argument("--base-mode", choices=["auto", "session", "fresh"], default="auto")
    parser.add_argument("--base-cache", type=Path, default=Path("outputs/base-cache"))
    parser.add_argument(
        "--skip-checkpoint", action="store_true", help="Evaluate the merge in memory and keep scores only"
    )
    parser.add_argument(
        "--reward-profile",
        choices=["two-to-one"],
        help="2 for formatted correct, 1 for other correct, 0 for wrong. Preserve binary PRIME and fixed pairs.",
    )
    parser.add_argument(
        "--pairs-jsonl",
        type=Path,
        default=None,
        help="Optional precomputed preference pairs JSONL for dpo/ipo/orpo (replaces +/-1 gold pairs).",
    )
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps for dpo/ipo/orpo.")
    parser.add_argument("--ipo-tau", type=float, default=None, help="Override IPO tau hyperparameter.")
    parser.add_argument("--ipo-length-norm", action="store_true", help="Enable IPO length normalization.")
    parser.add_argument("--value-lr", type=float, default=None, help="Override critic learning rate for ppo/vapo.")
    parser.add_argument("--rollout-batch-size", type=int, default=1, help="Prompts per rollout for online trainers.")
    parser.add_argument("--ppo-epochs", type=int, default=None, help="Override PPO n_epochs.")
    parser.add_argument("--ppo-mini-batch", type=int, default=None, help="Override PPO mini-batch size.")
    parser.add_argument(
        "--copo-no-original-pairs",
        action="store_true",
        help="Train COPO purely on online rollouts without appending gold original_pairs.",
    )
    parser.add_argument(
        "--copo-update-ref-every", type=int, default=None, help="Override COPO update_reference_every."
    )
    parser.add_argument(
        "--encoder-fp16",
        action="store_true",
        help="Load COPO frozen feature encoder in float16 to reduce VRAM usage.",
    )
    args = parser.parse_args()
    eval_limit = args.max_new_tokens if args.eval_max_new_tokens is None else args.eval_max_new_tokens
    if eval_limit < 1 or args.grad_accum < 1 or args.rollout_batch_size < 1:
        parser.error("--eval-max-new-tokens, --grad-accum, and --rollout-batch-size must be positive")
    if args.pairs_jsonl is not None and args.algorithm not in {"ipo", "orpo", "dpo"}:
        parser.error("--pairs-jsonl is only supported for dpo, ipo, and orpo")
    if (
        min(args.train_size, args.eval_size, args.max_new_tokens, args.eval_batch_size, args.lora_r, args.lr) <= 0
        or args.group_size < 2
    ):
        parser.error("Use positive settings and group size >= 2")
    name = args.algorithm
    strict = args.scoring == "strict"
    if args.reward_profile:
        if strict or args.format_bonus is not None:
            parser.error("two-to-one requires legacy scoring without --format-bonus")
        if name not in {"prime", "ipo", "orpo", "dpo"}:
            args.format_bonus = 1.0
    bonus = 0.0
    if args.format_bonus is not None:
        if strict or name in {"prime", "ipo", "orpo", "dpo"} or not 0 <= args.format_bonus <= 1:
            parser.error("--format-bonus requires a supported online legacy trainer and a value in [0, 1]")
        bonus = args.format_bonus

    from huggingface_hub import hf_hub_download
    from lm_eval.api.instance import Instance
    from lm_eval.models.huggingface import HFLM
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

    from peft import LoraConfig, get_peft_model

    assert torch.cuda.is_available(), "Select a GPU runtime (T4)"
    device = "cuda"
    set_seed(args.seed)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)

    def read_split(split):
        path = hf_hub_download(
            "openai/gsm8k",
            f"main/{split}-00000-of-00001.parquet",
            repo_type="dataset",
            revision=DATA_REVISION,
        )
        return pq.read_table(path).to_pylist()

    print("Loading GSM8K training and test data...", flush=True)
    train_all, test_all = read_split("train"), read_split("test")
    rows = select_rows(train_all, test_all, args.train_size, args.eval_size, args.seed, fresh_test=args.fresh_test)
    print(
        f"Selected {len(rows['train'])} train, {len(rows['test'])} test (excluded {rows['excluded_overlap_keys']} overlapping keys)",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    tok.model_input_names = ["input_ids", "attention_mask"]

    eval_prompts = [format_prompt(tok, test_all[i]["question"]) for i in rows["test"]]
    eval_targets = [gold_answer(test_all[i]) for i in rows["test"]]
    prompt_sha = hashlib.sha256(json.dumps(eval_prompts).encode()).hexdigest()

    def evaluate(model, label):
        t0 = time.time()
        model.eval()
        backend = HFLM(pretrained=model, tokenizer=tok, batch_size=args.eval_batch_size, device=device)
        requests = [
            Instance(
                request_type="generate_until",
                doc={},
                arguments=(
                    p,
                    {
                        "until": [tok.eos_token] if tok.eos_token else [],
                        "max_gen_toks": eval_limit,
                        "do_sample": False,
                        "temperature": 0.0,
                    },
                ),
                idx=i,
                metadata=("gsm8k_cot", i, 1),
            )
            for i, p in enumerate(eval_prompts)
        ]
        print(f"Evaluating {label} on {len(requests)} questions", flush=True)
        answers = backend.generate_until(requests)
        elapsed = round(time.time() - t0, 1)
        with (out / f"{label.lower()}_answers.jsonl").open("w", encoding="utf8") as stream:
            for idx, answer, target in zip(rows["test"], answers, eval_targets, strict=True):
                record = dict(
                    row=idx, answer=answer, target=target, tokens=len(tok.encode(answer, add_special_tokens=False))
                )
                print(json.dumps(record, ensure_ascii=False), file=stream)
        if label == "BASE" and report["model_revision"]:
            other = "legacy" if strict else "strict"
            alternate = summarize(answers, eval_targets, rows["test"], other, elapsed, label)
            report[f"base_{other}"] = alternate
            save_record(args.base_cache, dict(report, scoring=other, base=alternate))
        if label != "BASE" and not strict:
            # Score the same decoded answers again without another GPU pass.
            report["trained_strict"] = summarize(answers, eval_targets, rows["test"], "strict", elapsed, label)
        return summarize(answers, eval_targets, rows["test"], args.scoring, elapsed, label)

    report = {
        "model": args.model,
        "algorithm": name,
        "scoring": args.scoring,
        "dataset": "openai/gsm8k",
        "data_revision": DATA_REVISION,
        "seed": args.seed,
        "thinkrl_revision": os.getenv("THINKRL_REVISION"),
        "gpu": torch.cuda.get_device_name(),
        "versions": {p: version(p) for p in ("lm_eval", "torch", "transformers", "peft", "datasets")},
        "grader_version": GRADER_VERSION,
        "eos_token": tok.eos_token,
        "protocol": f"lm_eval HFLM generate_until, greedy CoT, max_new_tokens={eval_limit}",
        "prompt_sha256": prompt_sha,
        "rows": rows,
        "hyperparams": {
            "format_bonus": bonus,
            "reward_rule": "on_policy_pairs"
            if args.pairs_jsonl is not None
            else "two_to_one"
            if bonus == 1
            else "correct_only_v2"
            if name not in {"ipo", "dpo", "orpo"}
            else "preference_pairs",
            "train_size": len(rows["train"]),
            "eval_size": len(rows["test"]),
            "eval_max_new_tokens": eval_limit,
            "group_size": args.group_size,
            "max_new_tokens": args.max_new_tokens,
            "learning_rate": args.lr,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": 0.0,
        },
    }

    print(f"Loading {args.model} in float16...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.model_revision, torch_dtype=torch.float16
    ).to(device)
    report["model_revision"] = base_model.config._commit_hash
    # Resolve a moving ref once, then pin any separate critic or reward backbone.
    args.model_revision = report["model_revision"] or args.model_revision
    report["eval_batch_size"] = args.eval_batch_size
    from base_scores import resolve_base, save_record

    resolve_base(
        report,
        lambda: evaluate(base_model, "BASE"),
        args.base_cache,
        Path(__file__).with_name("baselines"),
        args.base_mode,
    )
    report[f"base_{args.scoring}"] = report["base"]
    (out / "base.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")

    if args.base_only:
        return

    # Cache hits and fresh evaluations must start training from the same RNG state.
    set_seed(args.seed)
    # Attach LoRA adapters (trainable weights stay fp32 for stable AdamW updates on T4)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    print(f"LoRA trainable params: {trainable:,} / {total_p:,} ({100 * trainable / total_p:.2f}%)", flush=True)
    report["hyperparams"]["trainable_params"] = trainable
    report["hyperparams"]["total_params"] = total_p

    dataset = []
    for i in rows["train"]:
        p = format_prompt(tok, train_all[i]["question"])
        ids = torch.tensor(tok.encode(p, add_special_tokens=False))
        dataset.append(
            {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "prompt_text": p,
                "target": gold_answer(train_all[i]),
            }
        )

    stats = dict(
        hits=0, formatted=0, samples=0, mixed_groups=0, groups=0, reward_sum=0.0, format_only=0, wrong_formatted=0
    )

    # Per-rollout aggregates expose shortening and repeated answers without storing training text.
    rollout_stats = []

    def reward_fn(prompts, completions, targets):
        scores = []
        for comp, tgt in zip(completions, targets, strict=True):
            r, c, f = verified_reward(comp, tgt, strict, bonus)
            stats["hits"] += c
            stats["formatted"] += f
            stats["format_only"] += int(not c and r > 0)
            stats["wrong_formatted"] += int(not c and f)
            stats["samples"] += 1
            stats["reward_sum"] += r
            scores.append(r)
        update_groups(stats, scores, args.group_size)
        if scores:
            texts = [text.strip() for text in completions]
            rollout_stats.append(
                dict(
                    samples=len(scores),
                    mean_chars=sum(map(len, texts)) / len(scores),
                    unique_answers=len(set(texts)),
                    mean_reward=sum(scores) / len(scores),
                )
            )
        return torch.tensor(scores, dtype=torch.float32)

    lora_snapshot = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.0, foreach=False)
    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        num_return_sequences=args.group_size,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
        do_sample=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )

    if name not in {"ipo", "orpo", "dpo"}:
        report["training_sampling"] = {
            key: getattr(gen_cfg, key) for key in ("temperature", "top_k", "top_p", "repetition_penalty")
        }
        print("Training sampling", report["training_sampling"], flush=True)
    torch.cuda.reset_peak_memory_stats()
    t_train = time.time()
    model.config.use_cache = True
    updates = []
    handle = optimizer.register_step_post_hook(lambda *_: updates.append(1))
    print(f"Training {name} on {len(dataset)} questions", flush=True)
    method_settings = fit(
        args, model, tok, dataset, [train_all[i]["answer"] for i in rows["train"]], reward_fn, optimizer, gen_cfg
    )
    report["hyperparams"].update(method_settings or {})
    handle.remove()
    train_seconds = round(time.time() - t_train, 1)
    peak_mib = round(torch.cuda.max_memory_allocated() / 1024**2)

    # Verify trainable LoRA parameters updated and remained finite
    max_delta = 0.0
    for n, p in model.named_parameters():
        if p.requires_grad:
            if not torch.isfinite(p).all().item():
                raise RuntimeError(f"Non-finite LoRA parameter: {n}")
            d = (p.detach().float().cpu() - lora_snapshot[n]).abs().max().item()
            max_delta = max(max_delta, d)
    del lora_snapshot

    stats.update(
        {
            "steps": len(updates),
            "train_seconds": train_seconds,
            "peak_allocated_mib": peak_mib,
            "max_lora_weight_delta": max_delta,
            "weights_changed": max_delta > 0,
            "train_accuracy": stats["hits"] / max(1, stats["samples"]),
            "train_format_rate": stats["formatted"] / max(1, stats["samples"]),
            "mixed_group_rate": stats["mixed_groups"] / max(1, stats["groups"]),
            "mean_reward": stats["reward_sum"] / max(1, stats["samples"]),
        }
    )
    stats["rollouts"] = rollout_stats
    if not stats["samples"]:
        stats = {
            k: stats[k]
            for k in ("steps", "train_seconds", "peak_allocated_mib", "max_lora_weight_delta", "weights_changed")
        }
    if not max_delta:
        print("WARNING: no LoRA update. Treat this run as an unchanged model.")
    print("Training summary:", json.dumps(stats, indent=2), flush=True)
    report["training"] = stats

    # Save LoRA adapter separately and merge into base weights for clean lm_eval
    if not args.skip_checkpoint:
        model.save_pretrained(out / "lora_adapter")
    merged = model.merge_and_unload(safe_merge=True)
    if not args.skip_checkpoint:
        checkpoint_dir = out / "checkpoint"
        merged.save_pretrained(checkpoint_dir)
        tok.save_pretrained(checkpoint_dir)
    del model, optimizer, trainable_params
    gc.collect()
    torch.cuda.empty_cache()

    report[name] = evaluate(merged, name)
    report["delta_percentage_points"] = {
        "accuracy": round(100 * (report[name]["accuracy"] - report["base"]["accuracy"]), 2),
        "format_rate": round(100 * (report[name]["format_rate"] - report["base"]["format_rate"]), 2),
    }
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print("Delta (pp):", report["delta_percentage_points"], flush=True)


if __name__ == "__main__":
    main()
