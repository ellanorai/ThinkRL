"""Overnight RTX 4060 benchmark for the 5 fixed methods: dpo, ipo, orpo, ppo, copo.

Key fixes vs. run_4060.py:
- Offline methods (dpo, ipo, orpo) share verified on-policy CoT pairs generated from the
  base model (closest-length wrong pair), eliminating both +/-1 edit-distance collapse
  and terse GSM8K ``<<...=...>>`` gold-solution style compression.
- Each algorithm uses its own calibrated learning rate and stability settings instead of
  a uniform lr=2e-5 override.
- PPO uses the zero-variance advantage-normalization guard with rollout_batch_size=2,
  group_size=4, mini_batch=2, ppo_epochs=2, and value_lr=5e-5.
- COPO runs purely online (no terse gold original_pairs), anchors against a reference
  updated every 16 iterations, and loads its frozen feature_encoder in float16.

Usage:
    python examples/colab/run_5_algos_overnight.py            # ~3.5-4.5h overnight (seed 42)
    python examples/colab/run_5_algos_overnight.py --seeds 42 43
    python examples/colab/run_5_algos_overnight.py --smoke    # fast end-to-end check
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import gc
import hashlib
import json
from math import comb
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

from live_progress import duration, run_live
import run_overnight as runner


METHODS = ("dpo", "ipo", "orpo", "ppo", "copo")
OFFLINE_PAIRS = {"dpo", "ipo", "orpo"}
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


@dataclass(frozen=True)
class Profile:
    eval_size: int
    eval_max_new_tokens: int
    eval_batch_size: int
    pair_pool_size: int
    pair_target: int
    pair_samples: int
    pair_max_new_tokens: int
    pair_gen_batch_size: int
    online_train_size: int
    group_size: int
    online_max_new_tokens: int
    grad_accum: int
    ipo_tau: float
    dpo_lr: str
    ipo_lr: str
    orpo_lr: str
    ppo_lr: str
    ppo_value_lr: str
    ppo_rollout_batch: int
    ppo_epochs: int
    ppo_mini_batch: int
    copo_lr: str
    copo_update_ref_every: int


OVERNIGHT = Profile(
    eval_size=256,
    eval_max_new_tokens=384,
    eval_batch_size=4,
    pair_pool_size=512,
    pair_target=256,
    pair_samples=4,
    pair_max_new_tokens=320,
    pair_gen_batch_size=4,
    online_train_size=128,
    group_size=4,
    online_max_new_tokens=256,
    grad_accum=4,
    ipo_tau=5.0,
    dpo_lr="1e-6",
    ipo_lr="1e-6",
    orpo_lr="1e-5",
    ppo_lr="5e-6",
    ppo_value_lr="5e-5",
    ppo_rollout_batch=2,
    ppo_epochs=2,
    ppo_mini_batch=2,
    copo_lr="1e-6",
    copo_update_ref_every=16,
)

SMOKE = Profile(
    eval_size=8,
    eval_max_new_tokens=96,
    eval_batch_size=4,
    pair_pool_size=24,
    pair_target=8,
    pair_samples=4,
    pair_max_new_tokens=96,
    pair_gen_batch_size=2,
    online_train_size=8,
    group_size=4,
    online_max_new_tokens=64,
    grad_accum=2,
    ipo_tau=5.0,
    dpo_lr="1e-6",
    ipo_lr="1e-6",
    orpo_lr="1e-5",
    ppo_lr="5e-6",
    ppo_value_lr="5e-5",
    ppo_rollout_batch=2,
    ppo_epochs=2,
    ppo_mini_batch=2,
    copo_lr="1e-6",
    copo_update_ref_every=4,
)


def options_for_method(
    name: str,
    profile: Profile,
    *,
    seed: int,
    base_cache: Path,
    pairs_jsonl: Path,
    model: str,
    model_revision: str,
) -> list[str]:
    common = [
        "--model",
        model,
        "--model-revision",
        model_revision,
        "--eval-size",
        str(profile.eval_size),
        "--eval-max-new-tokens",
        str(profile.eval_max_new_tokens),
        "--eval-batch-size",
        str(profile.eval_batch_size),
        "--scoring",
        "legacy",
        "--base-mode",
        "session",
        "--base-cache",
        str(base_cache),
        "--seed",
        str(seed),
        "--fresh-test",
        "--inspect-every",
        "0",
        "--skip-checkpoint",
        "--lora-r",
        "16",
        "--lora-alpha",
        "32",
        "--reward-profile",
        "two-to-one",
    ]
    if name == "dpo":
        return [
            *common,
            "--train-size",
            str(profile.pair_target),
            "--group-size",
            str(profile.group_size),
            "--max-new-tokens",
            str(profile.pair_max_new_tokens),
            "--lr",
            profile.dpo_lr,
            "--grad-accum",
            str(profile.grad_accum),
            "--pairs-jsonl",
            str(pairs_jsonl),
        ]
    if name == "ipo":
        return [
            *common,
            "--train-size",
            str(profile.pair_target),
            "--group-size",
            str(profile.group_size),
            "--max-new-tokens",
            str(profile.pair_max_new_tokens),
            "--lr",
            profile.ipo_lr,
            "--grad-accum",
            str(profile.grad_accum),
            "--ipo-tau",
            str(profile.ipo_tau),
            "--ipo-length-norm",
            "--pairs-jsonl",
            str(pairs_jsonl),
        ]
    if name == "orpo":
        return [
            *common,
            "--train-size",
            str(profile.pair_target),
            "--group-size",
            str(profile.group_size),
            "--max-new-tokens",
            str(profile.pair_max_new_tokens),
            "--lr",
            profile.orpo_lr,
            "--grad-accum",
            str(profile.grad_accum),
            "--pairs-jsonl",
            str(pairs_jsonl),
        ]
    if name == "ppo":
        return [
            *common,
            "--train-size",
            str(profile.online_train_size),
            "--group-size",
            str(profile.group_size),
            "--max-new-tokens",
            str(profile.online_max_new_tokens),
            "--lr",
            profile.ppo_lr,
            "--value-lr",
            profile.ppo_value_lr,
            "--rollout-batch-size",
            str(profile.ppo_rollout_batch),
            "--ppo-epochs",
            str(profile.ppo_epochs),
            "--ppo-mini-batch",
            str(profile.ppo_mini_batch),
        ]
    if name == "copo":
        return [
            *common,
            "--train-size",
            str(profile.online_train_size),
            "--group-size",
            str(profile.group_size),
            "--max-new-tokens",
            str(profile.online_max_new_tokens),
            "--lr",
            profile.copo_lr,
            "--copo-no-original-pairs",
            "--copo-update-ref-every",
            str(profile.copo_update_ref_every),
            "--encoder-fp16",
        ]
    raise ValueError(f"Unknown method: {name}")


def select_best_pair(candidates: list[dict]) -> tuple[dict, dict] | None:
    """Pick the best correct candidate and the wrong candidate closest in token length."""
    correct = [c for c in candidates if c["reward"] > 0]
    wrong = [c for c in candidates if c["reward"] == 0]
    if not correct or not wrong:
        return None
    correct_lens = sorted(len(c["token_ids"]) for c in correct)
    median_len = correct_lens[len(correct_lens) // 2]
    chosen = max(correct, key=lambda c: (c["reward"], int(c["ended_eos"]), -abs(len(c["token_ids"]) - median_len)))
    chosen_len = len(chosen["token_ids"])
    rejected_candidates = [w for w in wrong if w["token_ids"] != chosen["token_ids"]]
    if not rejected_candidates:
        return None
    rejected = min(rejected_candidates, key=lambda w: (abs(len(w["token_ids"]) - chosen_len), -int(w["ended_eos"])))
    return chosen, rejected


def generate_pairs_child(args: argparse.Namespace) -> None:
    """Generate verified on-policy CoT preference pairs from the base model on GPU."""
    from benchmark_gsm8k_lora import DATA_REVISION, format_prompt, gold_answer, select_rows, verified_reward
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    assert torch.cuda.is_available(), "CUDA GPU is required for on-policy pair generation"
    set_seed(args.seed)

    def read_split(split: str):
        path = hf_hub_download(
            "openai/gsm8k",
            f"main/{split}-00000-of-00001.parquet",
            repo_type="dataset",
            revision=DATA_REVISION,
        )
        return pq.read_table(path).to_pylist()

    train_all, test_all = read_split("train"), read_split("test")
    rows = select_rows(train_all, test_all, args.pair_pool_size, args.eval_size, args.seed, fresh_test=True)
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    tok.model_input_names = ["input_ids", "attention_mask"]

    print(
        f"Loading {args.model} ({args.model_revision[:8]}) in float16 for on-policy pair generation...",
        flush=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.model_revision, torch_dtype=torch.float16
    ).cuda()
    model.eval()

    pool = rows["train"]
    eos_id = tok.eos_token_id
    pairs: list[dict] = []
    scanned = 0
    all_wrong = 0
    all_correct = 0
    chosen_lens: list[int] = []
    rejected_lens: list[int] = []
    chosen_calc = 0
    chosen_fmt = 0
    rejected_fmt = 0
    t0 = time.time()

    with torch.no_grad():
        for start in range(0, len(pool), args.pair_gen_batch_size):
            if len(pairs) >= args.pair_target:
                break
            batch_indices = pool[start : start + args.pair_gen_batch_size]
            prompts = [format_prompt(tok, train_all[i]["question"]) for i in batch_indices]
            targets = [gold_answer(train_all[i]) for i in batch_indices]
            prompt_id_lists = [tok.encode(p, add_special_tokens=False) for p in prompts]

            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            out = model.generate(
                **enc,
                max_new_tokens=args.pair_max_new_tokens,
                num_return_sequences=args.pair_samples,
                do_sample=True,
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                repetition_penalty=1.0,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_id,
            )
            gen_ids = out[:, enc["input_ids"].shape[1] :].tolist()

            for b_idx, (row_idx, p_ids, tgt) in enumerate(zip(batch_indices, prompt_id_lists, targets, strict=True)):
                scanned += 1
                group_rows = gen_ids[b_idx * args.pair_samples : (b_idx + 1) * args.pair_samples]
                candidates = []
                for seq in group_rows:
                    ended_eos = False
                    if eos_id is not None and eos_id in seq:
                        seq = seq[: seq.index(eos_id) + 1]
                        ended_eos = True
                    elif tok.pad_token_id is not None and tok.pad_token_id in seq:
                        seq = seq[: seq.index(tok.pad_token_id)]
                    if not seq:
                        continue
                    text = tok.decode(seq, skip_special_tokens=True)
                    reward, correct, formatted = verified_reward(text, tgt, strict=False, bonus=1.0)
                    candidates.append(
                        dict(
                            token_ids=seq,
                            text=text,
                            reward=float(reward),
                            correct=int(correct),
                            formatted=int(formatted),
                            ended_eos=ended_eos,
                        )
                    )
                if not candidates:
                    all_wrong += 1
                    continue
                if all(c["reward"] == 0 for c in candidates):
                    all_wrong += 1
                    continue
                if all(c["reward"] > 0 for c in candidates):
                    all_correct += 1
                    continue
                picked = select_best_pair(candidates)
                if picked is None:
                    continue
                chosen, rejected = picked
                chosen_ids = p_ids + chosen["token_ids"]
                rejected_ids = p_ids + rejected["token_ids"]
                pairs.append(
                    {
                        "question_row": row_idx,
                        "prompt_length": len(p_ids),
                        "chosen_input_ids": chosen_ids,
                        "chosen_attention_mask": [1] * len(chosen_ids),
                        "rejected_input_ids": rejected_ids,
                        "rejected_attention_mask": [1] * len(rejected_ids),
                        "chosen_reward": chosen["reward"],
                        "rejected_reward": rejected["reward"],
                        "chosen_formatted": chosen["formatted"],
                        "rejected_formatted": rejected["formatted"],
                        "chosen_ended_eos": chosen["ended_eos"],
                        "rejected_ended_eos": rejected["ended_eos"],
                    }
                )
                chosen_lens.append(len(chosen["token_ids"]))
                rejected_lens.append(len(rejected["token_ids"]))
                chosen_calc += int("<<" in chosen["text"] and ">>" in chosen["text"])
                chosen_fmt += chosen["formatted"]
                rejected_fmt += rejected["formatted"]
                if len(pairs) >= args.pair_target:
                    break

            elapsed = time.time() - t0
            print(
                f"Pair gen scanned={scanned}/{len(pool)} collected={len(pairs)}/{args.pair_target} "
                f"all_wrong={all_wrong} all_correct={all_correct} elapsed={duration(elapsed)}",
                flush=True,
            )

    if not pairs:
        raise RuntimeError("No mixed on-policy preference pairs were collected.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8") as stream:
        for row in pairs:
            print(json.dumps(row), file=stream)

    stats = {
        "model": args.model,
        "model_revision": args.model_revision,
        "seed": args.seed,
        "scanned_prompts": scanned,
        "pair_pool_size": args.pair_pool_size,
        "pair_target": args.pair_target,
        "pair_samples": args.pair_samples,
        "pair_max_new_tokens": args.pair_max_new_tokens,
        "pairs_collected": len(pairs),
        "all_wrong_prompts": all_wrong,
        "all_correct_prompts": all_correct,
        "chosen_mean_tokens": round(sum(chosen_lens) / len(chosen_lens), 1),
        "rejected_mean_tokens": round(sum(rejected_lens) / len(rejected_lens), 1),
        "mean_abs_len_diff": round(sum(abs(a - b) for a, b in zip(chosen_lens, rejected_lens)) / len(pairs), 1),
        "chosen_format_rate": round(chosen_fmt / len(pairs), 4),
        "rejected_format_rate": round(rejected_fmt / len(pairs), 4),
        "chosen_calc_tag_rate": round(chosen_calc / len(pairs), 4),
        "elapsed_seconds": round(time.time() - t0, 1),
        "pairs_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_name("pairs_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")
    print("Pair stats:", json.dumps(stats, indent=2), flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def preflight(model: str, model_revision: str, eval_size: int, pair_pool_size: int, seed: int) -> None:
    """Confirm CUDA, dependencies, cached model/tokenizer, and GSM8K splits."""
    from benchmark_gsm8k_lora import DATA_REVISION, select_rows
    from huggingface_hub import hf_hub_download
    from lm_eval.models.huggingface import HFLM
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")
    gpu = torch.cuda.get_device_name()
    print(f"GPU: {gpu} | torch {torch.__version__} | {HFLM.__name__}", flush=True)
    if "4060" not in gpu:
        print(f"WARNING: expected RTX 4060, running on {gpu}", flush=True)

    def split(name: str):
        path = hf_hub_download(
            "openai/gsm8k", f"main/{name}-00000-of-00001.parquet", repo_type="dataset", revision=DATA_REVISION
        )
        return pq.read_table(path).to_pylist()

    train, test = split("train"), split("test")
    rows = select_rows(train, test, pair_pool_size, eval_size, seed, fresh_test=True)
    tok = AutoTokenizer.from_pretrained(model, revision=model_revision)
    print(
        f"Tokenizer OK: pad={tok.pad_token_id} eos={tok.eos_token_id} | "
        f"train_pool={len(rows['train'])} test={len(rows['test'])} overlap_excluded={rows['excluded_overlap_keys']}",
        flush=True,
    )


def paired_changes(base: dict, trained: dict, test_rows: list[int]) -> tuple[int, int, float]:
    old, new = (set(score["correct_rows"]) for score in (base, trained))
    allowed = set(test_rows)
    if len(old) != base["correct"] or len(new) != trained["correct"] or not (old | new).issubset(allowed):
        raise ValueError("Inconsistent paired score rows")
    wins, losses = len(new - old), len(old - new)
    n = wins + losses
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / (2**n))
    return wins, losses, p


def answer_diagnostics(path: Path) -> dict[str, float]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    n = max(1, len(rows))
    return {
        "avg_tokens": round(sum(r["tokens"] for r in rows) / n, 1),
        "pct_start_hash": round(100 * sum(r["answer"].lstrip().startswith("####") for r in rows) / n, 1),
        "pct_calc_tags": round(100 * sum("<<" in r["answer"] and ">>" in r["answer"] for r in rows) / n, 1),
        "pct_for_example_42": round(100 * sum("for example: 42" in r["answer"].lower() for r in rows) / n, 1),
    }


def write_comparison(folder: Path, seeds: list[int], methods: tuple[str, ...]) -> bool:
    fields = [
        "seed",
        "algorithm",
        "status",
        "total",
        "base_correct",
        "new_correct",
        "delta_pp",
        "base_strict_correct",
        "strict_correct",
        "strict_delta_pp",
        "wins",
        "losses",
        "paired_p",
        "bonferroni_p",
        "avg_chars",
        "avg_tokens",
        "pct_start_hash",
        "pct_calc_tags",
        "pct_for_example_42",
        "learning_rate",
        "reward_rule",
        "optimizer_steps",
        "peak_mib",
        "seconds",
    ]
    issues = []
    out_rows = []
    for seed in seeds:
        seed_dir = folder / f"seed-{seed}"
        for name in methods:
            res_path = seed_dir / "jobs" / name / "results.json"
            ans_path = seed_dir / "jobs" / name / f"{name}_answers.jsonl"
            try:
                result = json.loads(res_path.read_text(encoding="utf8"))
                score, train, hp = result[name], result["training"], result["hyperparams"]
                total = score["total"]
                base_c = result["base"]["correct"]
                new_c = score["correct"]
                delta_pp = round(100 * (new_c - base_c) / total, 2)
                base_s = result["base_strict"]["correct"]
                new_s = result["trained_strict"]["correct"]
                wins, losses, p = paired_changes(result["base"], score, result["rows"]["test"])
                diag = answer_diagnostics(ans_path) if ans_path.exists() else {}
                changed = train["weights_changed"] and train["steps"] > 0
                collapsed = (
                    diag.get("pct_start_hash", 0.0) >= 20.0
                    or score["avg_chars"] < 150.0
                    or delta_pp <= -10.0
                )
                status = "COLLAPSED" if collapsed else ("ok" if changed else "no update")
                if status != "ok":
                    issues.append(f"seed={seed} {name}: {status} (delta_pp={delta_pp}, diag={diag})")
                out_rows.append(
                    dict(
                        seed=seed,
                        algorithm=name,
                        status=status,
                        total=total,
                        base_correct=base_c,
                        new_correct=new_c,
                        delta_pp=delta_pp,
                        base_strict_correct=base_s,
                        strict_correct=new_s,
                        strict_delta_pp=round(100 * (new_s - base_s) / total, 2),
                        wins=wins,
                        losses=losses,
                        paired_p=round(p, 6),
                        bonferroni_p=round(min(1.0, p * len(methods)), 6),
                        avg_chars=score["avg_chars"],
                        avg_tokens=diag.get("avg_tokens"),
                        pct_start_hash=diag.get("pct_start_hash"),
                        pct_calc_tags=diag.get("pct_calc_tags"),
                        pct_for_example_42=diag.get("pct_for_example_42"),
                        learning_rate=hp.get("learning_rate"),
                        reward_rule=hp.get("reward_rule"),
                        optimizer_steps=train["steps"],
                        peak_mib=train["peak_allocated_mib"],
                        seconds=round(train["train_seconds"] + score["eval_seconds"], 1),
                    )
                )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                issues.append(f"seed={seed} {name}: {exc}")
                out_rows.append(dict(seed=seed, algorithm=name, status="check logs"))

    csv_path = folder / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)

    print("\n=== 5-ALGORITHM COMPARISON ===", flush=True)
    for row in out_rows:
        print(
            f"seed={row.get('seed')} {row['algorithm']:5s} {row['status']:9s} "
            f"acc={row.get('new_correct')}/{row.get('total')} (delta={row.get('delta_pp')}pp) "
            f"strict={row.get('strict_correct')} chars={row.get('avg_chars')} "
            f"start#={row.get('pct_start_hash')}% <<>>={row.get('pct_calc_tags')}%",
            flush=True,
        )
    if issues:
        (folder / "issues.txt").write_text("\n".join(issues) + "\n", encoding="utf8")
    return bool(issues)


def package(folder: Path) -> Path:
    archive = folder.with_suffix(".zip")
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix in {".json", ".jsonl", ".csv", ".txt", ".log"}:
                bundle.write(path, path.relative_to(folder))
    with ZipFile(archive) as bundle:
        bad = bundle.testzip()
        if bad:
            raise RuntimeError(f"ZIP verification failed on {bad}")
    print(f"Packaged results: {archive}", flush=True)
    return archive


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run a tiny end-to-end check instead of the full run.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Random seeds to run.")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--skip-pair-gen", type=Path, default=None, help="Reuse an existing pairs.jsonl file.")
    parser.add_argument("--output", type=Path, default=None)
    # Internal child commands so GPU memory is released between stages.
    parser.add_argument("--_preflight", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_gen-pairs", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=42, help=argparse.SUPPRESS)
    parser.add_argument("--eval-size", type=int, default=OVERNIGHT.eval_size, help=argparse.SUPPRESS)
    parser.add_argument("--pair-pool-size", type=int, default=OVERNIGHT.pair_pool_size, help=argparse.SUPPRESS)
    parser.add_argument("--pair-target", type=int, default=OVERNIGHT.pair_target, help=argparse.SUPPRESS)
    parser.add_argument("--pair-samples", type=int, default=OVERNIGHT.pair_samples, help=argparse.SUPPRESS)
    parser.add_argument(
        "--pair-max-new-tokens", type=int, default=OVERNIGHT.pair_max_new_tokens, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--pair-gen-batch-size", type=int, default=OVERNIGHT.pair_gen_batch_size, help=argparse.SUPPRESS
    )
    args = parser.parse_args()

    if args._preflight:
        preflight(args.model, args.model_revision, args.eval_size, args.pair_pool_size, args.seed)
        return 0
    if args._gen_pairs:
        generate_pairs_child(args)
        return 0

    profile = SMOKE if args.smoke else OVERNIGHT
    methods = tuple(args.methods)
    prefix = "gsm8k-5algo-smoke" if args.smoke else "gsm8k-5algo-overnight"
    folder = (args.output or runner.ROOT / "outputs" / datetime.now().strftime(f"{prefix}-%Y%m%d-%H%M%S-%f")).resolve()
    folder.mkdir(parents=True, exist_ok=False)

    branch = subprocess.run(
        ["git", "branch", "--show-current"], cwd=runner.ROOT, capture_output=True, text=True
    ).stdout.strip()
    env = runner.environment()
    env.update(HF_HUB_DISABLE_INTERACTIVE="1", TOKENIZERS_PARALLELISM="false")
    (folder / "run.json").write_text(
        json.dumps(
            dict(
                started=datetime.now().isoformat(),
                branch=branch,
                revision=env.get("THINKRL_REVISION"),
                model=args.model,
                model_revision=args.model_revision,
                smoke=args.smoke,
                seeds=args.seeds,
                methods=list(methods),
                profile=profile.__dict__,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )

    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    failed = False
    script_self = str(Path(__file__).resolve())
    try:
        for seed in args.seeds:
            seed_dir = folder / f"seed-{seed}"
            jobs_dir = seed_dir / "jobs"
            logs_dir = jobs_dir / "logs"
            logs_dir.mkdir(parents=True, exist_ok=False)
            base_cache = seed_dir / "base-cache"
            pairs_jsonl = args.skip_pair_gen.resolve() if args.skip_pair_gen else seed_dir / "pairs.jsonl"

            with (seed_dir / "setup.log").open("w", encoding="utf8", buffering=1) as setup_log:

                def show_setup(line: str, log=setup_log, seed=seed):
                    print(f"[seed={seed}] {line}", flush=True)
                    print(line, file=log, flush=True)

                show_setup("Running preflight...")
                run_live(
                    [
                        sys.executable,
                        "-u",
                        script_self,
                        "--_preflight",
                        "--model",
                        args.model,
                        "--model-revision",
                        args.model_revision,
                        "--eval-size",
                        str(profile.eval_size),
                        "--pair-pool-size",
                        str(profile.pair_pool_size),
                        "--seed",
                        str(seed),
                    ],
                    cwd=runner.ROOT,
                    env=env,
                    emit=show_setup,
                    idle_timeout=1800,
                )

                if any(m in OFFLINE_PAIRS for m in methods) and args.skip_pair_gen is None:
                    show_setup("Generating verified on-policy CoT preference pairs...")
                    run_live(
                        [
                            sys.executable,
                            "-u",
                            script_self,
                            "--_gen-pairs",
                            "--model",
                            args.model,
                            "--model-revision",
                            args.model_revision,
                            "--seed",
                            str(seed),
                            "--eval-size",
                            str(profile.eval_size),
                            "--pair-pool-size",
                            str(profile.pair_pool_size),
                            "--pair-target",
                            str(profile.pair_target),
                            "--pair-samples",
                            str(profile.pair_samples),
                            "--pair-max-new-tokens",
                            str(profile.pair_max_new_tokens),
                            "--pair-gen-batch-size",
                            str(profile.pair_gen_batch_size),
                            "--output",
                            str(pairs_jsonl),
                        ],
                        cwd=runner.ROOT,
                        env={**env, "HF_HUB_OFFLINE": "1"},
                        emit=show_setup,
                        idle_timeout=1800,
                    )

            job_env = {**env, "HF_HUB_OFFLINE": "1"}
            summary_path = jobs_dir / "summary.csv"
            with (
                (jobs_dir / "progress.log").open("w", encoding="utf8", buffering=1) as prog_log,
                summary_path.open("w", newline="", encoding="utf8") as summary_file,
            ):
                table = csv.DictWriter(summary_file, fieldnames=runner.FIELDS)
                table.writeheader()
                summary_file.flush()

                def show(message: str, log=prog_log, seed=seed):
                    text = f"{datetime.now():%H:%M:%S}  [seed={seed}] {message}"
                    print(text, file=log)
                    print(text, flush=True)

                for idx, name in enumerate(methods):
                    if (folder / "STOP").exists() or (jobs_dir / "STOP").exists():
                        show("STOP file found. Stopping queue.")
                        return 2
                    t0 = time.monotonic()
                    out_dir = jobs_dir / name
                    opts = options_for_method(
                        name,
                        profile,
                        seed=seed,
                        base_cache=base_cache,
                        pairs_jsonl=pairs_jsonl,
                        model=args.model,
                        model_revision=args.model_revision,
                    )
                    cmd = [sys.executable, "-u", str(runner.SCRIPT), "--algorithm", name, "--output", str(out_dir), *opts]
                    row = dict(algorithm=name, status="failed")
                    show(f"[{idx + 1}/{len(methods)}] {name} starting | args={' '.join(opts)}")
                    with (logs_dir / f"{name}.log").open("w", encoding="utf8", buffering=1) as detail:

                        def emit(line: str, name=name, detail=detail):
                            print(line, file=detail)
                            if "% done" in line or line.startswith(
                                ("Loading ", "Reusing ", "Evaluating ", "Training ", "WARNING:", "Selected ", "Delta")
                            ):
                                show(f"[{name}] {line}")

                        try:
                            run_live(cmd, cwd=runner.ROOT, env=job_env, emit=emit, idle_timeout=1800)
                            report = json.loads((out_dir / "results.json").read_text(encoding="utf8"))
                            train = report["training"]
                            row.update(
                                status="ok" if train["weights_changed"] else "unchanged",
                                base_correct=report["base"]["correct"],
                                trained_correct=report[name]["correct"],
                                total=report[name]["total"],
                                delta_pp=report["delta_percentage_points"]["accuracy"],
                                optimizer_steps=train["steps"],
                                weights_changed=train["weights_changed"],
                                peak_mib=train["peak_allocated_mib"],
                            )
                        except Exception as exc:
                            failed = True
                            traceback.print_exc(file=detail)
                            row["error"] = f"{type(exc).__name__} (see logs/{name}.log)"
                            with (jobs_dir / "errors.log").open("a", encoding="utf8") as err_log:
                                print(f"{datetime.now().isoformat()} {name} {exc}", file=err_log)
                                detail.flush()
                                tail = Path(detail.name).read_text(encoding="utf8").splitlines()[-35:]
                                print("\n".join(tail), file=err_log)
                    row["seconds"] = round(time.monotonic() - t0, 1)
                    table.writerow(row)
                    summary_file.flush()
                    show(f"[{name}] {row['status']} in {duration(row['seconds'])} (ETA updates per job)")
    except Exception:
        failed = True
        traceback.print_exc()
        (folder / "failure.txt").write_text(traceback.format_exc(), encoding="utf8")
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        failed = write_comparison(folder, args.seeds, methods) or failed
        package(folder)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
