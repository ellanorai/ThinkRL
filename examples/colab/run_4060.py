"""Run the 17 short GSM8K jobs on a prepared RTX 4060 machine. No prompts."""

import csv
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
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
SIZE = 16
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
ROW_HASH = "d511769c5c8666e76213a5e98251ba7f24e5114c0d340e809eaa9684da19b4c7"
PROMPT_HASH = "8df0fde0bc45caff1c4f2a282ce76c9258e8808726a95ed117c86e20fc247c9b"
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


for key in ("--train-size", "--eval-size"):
    OPTIONS[OPTIONS.index(key) + 1] = str(SIZE)


def preflight():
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
    rows = select_rows(train, test, SIZE, SIZE, 42)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision=REVISION)
    prompts = [format_prompt(tok, test[i]["question"]) for i in rows["test"]]
    if hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() != ROW_HASH or (
        hashlib.sha256(json.dumps(prompts).encode()).hexdigest() != PROMPT_HASH
    ):
        raise RuntimeError("GSM8K rows or prompts differ from the 16-question manifest.")


def compare(folder):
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
                    or hp["train_size"] != SIZE
                    or (name == "copo" and hp["ranker"] != "training_target")
                    or (not paired and name != "copo" and train["format_only"] != 0)
                    or result["prompt_sha256"] != PROMPT_HASH
                    or result["base"]["total"] != SIZE
                    or result["base_source"]["gpu"] != result["gpu"]
                    or score["total"] != SIZE
                    or (
                        not paired
                        and result["training_sampling"]
                        != dict(temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0)
                    )
                ):
                    raise ValueError("Unmatched settings, rewards or base score")
                hits, base = score["correct"], result["base"]["correct"]
                changed = train["weights_changed"] and train["steps"] > 0
                if not changed:
                    errors.append(f"{name} no policy update. Check rewards and logs.")
                table.writerow(
                    [
                        name,
                        "ok" if changed else "no update",
                        SIZE,
                        base,
                        result["base_strict"]["correct"],
                        hits,
                        round((hits - base) * 100 / SIZE, 2),
                        result["trained_strict"]["correct"],
                        score["avg_chars"],
                        train.get("format_only"),
                        train["steps"],
                        rule,
                    ]
                )
            except (OSError, ValueError, KeyError, TypeError) as error:
                errors.append(f"{name} {error}")
                table.writerow([name, "check logs", SIZE])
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


def main():
    require_branch()
    folder = runner.ROOT / "outputs" / datetime.now().strftime("gsm8k-4060-%Y%m%d-%H%M%S-%f")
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

            run(str(Path(__file__).resolve()), "--preflight")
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
            options = [*OPTIONS, "--base-cache", str(folder / "base-cache")]
            options[options.index("--base-mode") + 1] = "session"
            failed = bool(runner.run_queue(folder / "jobs", ready, env, options=options))
    except Exception:
        failed = True
        traceback.print_exc()
        (folder / "failure.txt").write_text(traceback.format_exc(), encoding="utf8")
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        failed = compare(folder) or failed
        package(folder)
    return int(failed)


if __name__ == "__main__":
    if sys.argv[1:] == ["--preflight"]:
        preflight()
    else:
        raise SystemExit(main())
