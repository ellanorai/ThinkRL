"""Run the 17 GSM8K checks or a paired benchmark on a prepared RTX 4060 machine. No prompts."""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
from math import comb
import os
from pathlib import Path
import subprocess
import sys
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

from live_progress import run_live
import run_overnight as runner


BRANCH = "fix/trainer-audit-colab"
JOBS = ("dr_grpo", *(m for m in runner.METHODS if m != "dr_grpo"))
PAIRS = {"dpo", "ipo", "orpo"}
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
ROW_HASH = "d511769c5c8666e76213a5e98251ba7f24e5114c0d340e809eaa9684da19b4c7"
PROMPT_HASH = "8df0fde0bc45caff1c4f2a282ce76c9258e8808726a95ed117c86e20fc247c9b"


@dataclass(frozen=True)
class Profile:
    train: int
    test: int
    rows: str
    prompts: str
    benchmark: bool = False


CHECK = Profile(16, 16, ROW_HASH, PROMPT_HASH)
BENCHMARK = Profile(
    64,
    128,
    "7edfdc6c0dbd9f0a0279b66b6117cacbea9fa235b0b69220ed9a93e2c2e97cb4",
    "235ff5e301f43427ba629a7d06a78e91e017de3ad1d67d43cc4628d2366c6ca0",
    True,
)

OPTIONS = [
    *runner.OPTIONS,
    "--reward-profile",
    "two-to-one",
    "--model-revision",
    REVISION,
    "--lr",
    "2e-5",
    "--lora-r",
    "16",
    "--lora-alpha",
    "32",
]


def options_for(profile):
    options = OPTIONS.copy()
    for key, size in (("--train-size", profile.train), ("--eval-size", profile.test)):
        options[options.index(key) + 1] = str(size)
    if profile.benchmark:
        options.extend(["--fresh-test", "--eval-max-new-tokens", "384"])
    return options


def preflight(profile=CHECK):
    """Run in a child with the same Python path and GPU as the actual jobs."""
    from benchmark_gsm8k_lora import DATA_REVISION, format_prompt, select_rows
    from huggingface_hub import hf_hub_download
    from lm_eval.models.huggingface import HFLM
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer

    if not torch.cuda.is_available() or "4060" not in torch.cuda.get_device_name():
        raise RuntimeError("This handoff requires an RTX 4060 on CUDA device 0.")
    print(torch.cuda.get_device_name(), torch.__version__, HFLM.__name__)
    for package, expected in (("transformers", "4.51.3"), ("lm_eval", "0.4.9.2"), ("peft", "0.13.2")):
        if version(package) != expected:
            raise RuntimeError(f"Need {package}=={expected}. Install examples/colab/requirements.txt.")

    def split(name):
        path = hf_hub_download(
            "openai/gsm8k", f"main/{name}-00000-of-00001.parquet", repo_type="dataset", revision=DATA_REVISION
        )
        return pq.read_table(path).to_pylist()

    train, test = split("train"), split("test")
    rows = select_rows(train, test, profile.train, profile.test, 42, fresh_test=profile.benchmark)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision=REVISION)
    prompts = [format_prompt(tok, test[i]["question"]) for i in rows["test"]]
    if hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() != profile.rows or (
        hashlib.sha256(json.dumps(prompts).encode()).hexdigest() != profile.prompts
    ):
        raise RuntimeError("GSM8K rows or prompts differ from the selected manifest.")


def paired_changes(base, trained, test_rows):
    """Count paired flips and compute an exact two-sided McNemar p-value."""
    old, new = (set(score["correct_rows"]) for score in (base, trained))
    if len(old) != base["correct"] or len(new) != trained["correct"] or not (old | new).issubset(test_rows):
        raise ValueError("Inconsistent paired score rows")
    wins, losses = len(new - old), len(old - new)
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / (2**n))
    return wins, losses, p


def compare(folder, profile=CHECK):
    baseline = None
    errors = []
    with (folder / "comparison.csv").open("w", newline="", encoding="utf8") as file:
        table = csv.writer(file)
        table.writerow(
            [
                "algorithm",
                "status",
                "total",
                "base_correct",
                "base_strict_correct",
                "new_correct",
                "change_vs_base_pp",
                "strict_correct",
                "avg_chars",
                "format_only_rewards",
                "optimizer_steps",
                "reward_rule",
                "base_accuracy_pct",
                "trained_accuracy_pct",
                "strict_change_pp",
                *(["wins", "losses", "paired_p", "bonferroni_p"] if profile.benchmark else []),
            ]
        )
        for name in JOBS:
            try:
                result = json.loads((folder / "jobs" / name / "results.json").read_text(encoding="utf8"))
                score, train, hp = result[name], result["training"], result["hyperparams"]
                paired = name in PAIRS
                rule = "preference_pairs" if paired else "correct_only_v2" if name == "prime" else "two_to_one"
                if (
                    result["algorithm"] != name
                    or result["model_revision"] != REVISION
                    or hp["reward_rule"] != rule
                    or hp["format_bonus"] != int(rule == "two_to_one")
                    or hp["train_size"] != profile.train
                    or (name == "copo" and hp["ranker"] != "training_target")
                    or (not paired and name != "copo" and train["format_only"] != 0)
                    or result["prompt_sha256"] != profile.prompts
                    or result["base"]["total"] != profile.test
                    or result["base_source"]["gpu"] != result["gpu"]
                    or score["total"] != profile.test
                    or (
                        not paired
                        and result["training_sampling"]
                        != dict(temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0)
                    )
                ):
                    raise ValueError("Unmatched settings, rewards or base score")
                hits, base = score["correct"], result["base"]["correct"]
                paired_stats = []
                if profile.benchmark:
                    rows = result["rows"]
                    if (
                        hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() != profile.rows
                        or hp["eval_max_new_tokens"] != 384
                        or hp["max_new_tokens"] != 256
                        or result["scoring"] != "legacy"
                        or result["base_strict"]["total"] != profile.test
                        or result["trained_strict"]["total"] != profile.test
                    ):
                        raise ValueError("Mismatched benchmark rows or protocol")
                    wins, losses, p = paired_changes(result["base"], score, rows["test"])
                    paired_changes(result["base_strict"], result["trained_strict"], rows["test"])
                    key = (
                        result["gpu"],
                        sorted(result["base"]["correct_rows"]),
                        sorted(result["base_strict"]["correct_rows"]),
                    )
                    if baseline is not None and baseline != key:
                        raise ValueError("Base predictions differ between jobs")
                    baseline = key
                    paired_stats = [wins, losses, p, min(1, p * len(JOBS))]
                changed = train["weights_changed"] and train["steps"] > 0
                if not changed:
                    errors.append(f"{name} no policy update. Check rewards and logs.")
                table.writerow(
                    [
                        name,
                        "ok" if changed else "no update",
                        profile.test,
                        base,
                        result["base_strict"]["correct"],
                        hits,
                        round((hits - base) * 100 / profile.test, 2),
                        result["trained_strict"]["correct"],
                        score["avg_chars"],
                        train.get("format_only"),
                        train["steps"],
                        rule,
                        round(100 * base / profile.test, 2),
                        round(100 * hits / profile.test, 2),
                        round(
                            100
                            * (result["trained_strict"]["correct"] - result["base_strict"]["correct"])
                            / profile.test,
                            2,
                        ),
                        *paired_stats,
                    ]
                )
            except (OSError, ValueError, KeyError, TypeError) as error:
                errors.append(f"{name} {error}")
                table.writerow([name, "check logs", profile.test])
    if errors:
        (folder / "incomplete.txt").write_text("\n".join(errors), encoding="utf8")
    return bool(errors)


def package(folder):
    archive = folder.with_suffix(".zip")
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix in {".json", ".jsonl", ".csv", ".txt", ".log"}:
                bundle.write(path, path.relative_to(folder))
    with ZipFile(archive) as bundle:
        if bundle.testzip():
            raise RuntimeError("ZIP verification failed")
    print(f"Send this file in the morning: {archive}", flush=True)


def require_branch():
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=runner.ROOT, text=True).strip()
    if branch != BRANCH:
        raise SystemExit(f"Expected {BRANCH}, got {branch or 'detached HEAD'}. No jobs started.")


def main(profile=CHECK, output=None):
    require_branch()
    prefix = "gsm8k-4060-benchmark" if profile.benchmark else "gsm8k-4060"
    folder = output or runner.ROOT / "outputs" / datetime.now().strftime(f"{prefix}-%Y%m%d-%H%M%S-%f")
    print(f"Each job uses {profile.train} training and {profile.test} test questions.", flush=True)
    folder.mkdir(parents=True)
    env = runner.environment()
    env.update(HF_HUB_DISABLE_INTERACTIVE="1", TOKENIZERS_PARALLELISM="false")
    print(f"Output folder {folder}", flush=True)
    print(f"Queued {len(JOBS)} trainers: {', '.join(JOBS)}", flush=True)
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # Keep Windows awake during the queue.
    failed = False
    try:
        checks = folder / "checks.json"
        with (folder / "checks.log").open("w", encoding="utf8") as log:

            def show(line):
                print(line, flush=True)
                print(line, file=log, flush=True)

            def run(*args):
                run_live([sys.executable, "-u", *args], cwd=runner.ROOT, env=env, emit=show, idle_timeout=1800)

            run(str(Path(__file__).resolve()), "--preflight", *(["--benchmark"] if profile.benchmark else []))
            try:
                run(
                    str(Path(__file__).with_name("check_equal_rewards.py")),
                    "--output",
                    str(checks),
                    "--group-size",
                    "2",
                    "--methods",
                    *JOBS,
                )
            except Exception:
                if not checks.exists():
                    raise
                show(traceback.format_exc())
        results = json.loads(checks.read_text(encoding="utf8"))["results"]
        ready = [name for name in JOBS if results.get(name, {}).get("weight_delta", 0) > 0]
        print("Passed controlled checks", ready, flush=True)
        if ready:
            env["HF_HUB_OFFLINE"] = "1"
            options = [*options_for(profile), "--base-cache", str(folder / "base-cache")]
            options[options.index("--base-mode") + 1] = "session"
            failed = bool(runner.run_queue(folder / "jobs", ready, env, options=options))
    except Exception:
        failed = True
        traceback.print_exc()
        (folder / "failure.txt").write_text(traceback.format_exc(), encoding="utf8")
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        failed = compare(folder, profile) or failed
        package(folder)
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Train on 64 questions and compare with base on 128 held-out questions",
    )
    parser.add_argument("--output", type=Path, help="New directory for the integration results")
    parser.add_argument("--preflight", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    selected = BENCHMARK if args.benchmark else CHECK
    if args.preflight:
        preflight(selected)
    else:
        raise SystemExit(main(selected, args.output))
