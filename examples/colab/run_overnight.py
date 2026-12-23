"""Run selected ThinkRL trainers sequentially, with a fresh CUDA process for each."""

import argparse
import csv
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from live_progress import duration, run_live


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).with_name("benchmark_gsm8k_lora.py")
METHODS = (
    "ipo",
    "orpo",
    "dapo",
    "grpo",
    "gspo",
    "rloo",
    "reinforce",
    "reinforce_pp",
    "kto",
    "ppo",
    "vapo",
    "copo",
    "dr_grpo",
    "papo",
    "prime",
    "star",
    "dpo",
)
OFFLINE = {"ipo", "orpo", "dpo"}
FIELDS = [
    "algorithm",
    "status",
    "base_correct",
    "trained_correct",
    "total",
    "delta_pp",
    "optimizer_steps",
    "weights_changed",
    "peak_mib",
    "seconds",
    "error",
]
OPTIONS = [
    "--model",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "--train-size",
    "128",
    "--eval-size",
    "250",
    "--group-size",
    "2",
    "--max-new-tokens",
    "256",
    "--eval-batch-size",
    "4",
    "--scoring",
    "legacy",
    "--base-mode",
    "auto",
    "--seed",
    "42",
    "--inspect-every",
    "0",
    "--skip-checkpoint",
]


def environment():
    env = dict(os.environ, PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2")
    paths = [ROOT]
    cuda = ROOT / ".venv" / "cuda"
    if cuda.is_dir():
        paths.insert(0, cuda)
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    if rev.returncode == 0:
        env["THINKRL_REVISION"] = rev.stdout.strip()
    return env


def run_queue(folder, methods, env, *, options=OPTIONS):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "logs").mkdir()
    (folder / "run.json").write_text(
        json.dumps(
            dict(
                pid=os.getpid(),
                started=datetime.now().isoformat(),
                methods=methods,
                options=options,
                revision=env.get("THINKRL_REVISION"),
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    # Initial estimates use the laptop's measured generation and evaluation times.
    train_count = int(options[options.index("--train-size") + 1])
    evaluation = int(options[options.index("--eval-size") + 1]) * 530 / 250
    seconds_per_prompt = 14
    if "--eval-max-new-tokens" in options:
        # Seed the estimate from the prior 128/250 laptop runs, then use measured job times.
        evaluation = (
            int(options[options.index("--eval-size") + 1])
            * 4
            * int(options[options.index("--eval-max-new-tokens") + 1])
            / 256
        )
        seconds_per_prompt = 30
    estimates = {True: [70 * train_count / 128 + evaluation], False: [train_count * seconds_per_prompt + evaluation]}
    failed = []
    with (
        (folder / "progress.log").open("w", encoding="utf8", buffering=1) as log,
        (folder / "summary.csv").open("w", encoding="utf8", newline="") as summary,
    ):
        table = csv.DictWriter(summary, fieldnames=FIELDS)
        table.writeheader()
        summary.flush()

        def show(message):
            text = f"{datetime.now():%H:%M:%S}  {message}"
            print(text, file=log)
            print(text, flush=True)

        def eta(remaining):
            seconds = sum(sum(estimates[m in OFFLINE]) / len(estimates[m in OFFLINE]) for m in remaining)
            return f"Queue remaining ~{duration(seconds)} | Finish ~{datetime.now() + timedelta(seconds=seconds):%a %H:%M}"

        show(f"Starting {len(methods)} trainers | {folder}")
        for index, name in enumerate(methods):
            if (folder / "STOP").exists():
                show("STOP file found. No more jobs will start.")
                return 2
            start = time.monotonic()
            output = folder / name
            tag = f"[{index + 1}/{len(methods)}] {name}"
            show(f"{tag} starting | {eta(methods[index:])}")
            row = dict(algorithm=name, status="failed")
            command = [sys.executable, "-u", str(SCRIPT), "--algorithm", name, "--output", str(output), *options]
            with (folder / "logs" / f"{name}.log").open("w", encoding="utf8", buffering=1) as detail:

                def emit(line, tag=tag):
                    print(line, file=detail)
                    if "% done" in line or line.startswith(
                        ("Loading ", "Reusing ", "Evaluating ", "Training ", "WARNING:", "Selected ")
                    ):
                        show(f"{tag} {line}")

                try:
                    run_live(command, cwd=ROOT, env=env, emit=emit, idle_timeout=1800)
                    report = json.loads((output / "results.json").read_text(encoding="utf8"))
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
                    estimates[name in OFFLINE].append(time.monotonic() - start)
                except Exception as exc:
                    traceback.print_exc(file=detail)
                    failed.append(name)
                    row["error"] = f"{type(exc).__name__} (see logs/{name}.log)"
                    with (folder / "errors.log").open("a", encoding="utf8") as errors:
                        print(f"{datetime.now().isoformat()} {name} {exc}", file=errors)
                        detail.flush()
                        print("\n".join(Path(detail.name).read_text(encoding="utf8").splitlines()[-35:]), file=errors)
            row["seconds"] = round(time.monotonic() - start, 1)
            table.writerow(row)
            summary.flush()
            show(
                f"{tag} {row['status']} in {duration(row['seconds'])} | {row.get('error', '')} {eta(methods[index + 1 :])}"
            )
        show(f"Finished {len(methods)} jobs | Failures: {', '.join(failed) or 'none'} | See summary.csv")
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip", nargs="*", choices=METHODS, default=[])
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs" / datetime.now().strftime("overnight-%Y%m%d-%H%M%S")
    )
    args = parser.parse_args()
    methods = [name for name in METHODS if name not in args.skip]
    if not methods:
        parser.error("No methods selected")
    return run_queue(args.output.resolve(), methods, environment())


if __name__ == "__main__":
    raise SystemExit(main())
