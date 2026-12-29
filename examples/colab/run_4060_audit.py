"""Verify CLI adapters, run 17 short trainer checks, then repeat the five-method 4060 benchmark."""

from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

from live_progress import run_live
import run_4060 as checks


def check_cli(device="cuda"):
    """Train and reload real LoRA adapters using a small local causal model and reward head."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from peft import PeftModel
    from thinkrl.cli.main import app
    from thinkrl.models.reward_model import RewardModel

    if device == "cuda" and (not torch.cuda.is_available() or "4060" not in torch.cuda.get_device_name()):
        raise RuntimeError("Expected an RTX 4060 with CUDA")
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        base, rm, data = root / "base", root / "reward", root / "train.jsonl"
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=64,
                eos_token_id=1,
                bos_token_id=1,
                pad_token_id=0,
            )
        )
        model.save_pretrained(base)
        RewardModel(model.model).save_pretrained(str(rm))
        backend = Tokenizer(models.WordLevel({f"w{i}": i for i in range(32)}, unk_token="w1"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, pad_token="w0", eos_token="w1", model_max_length=64
        )
        for path in (base, rm):
            tokenizer.save_pretrained(path)
        data.write_text("\n".join(json.dumps(dict(prompt=f"w{i} w3 ", chosen="w4", rejected="w5")) for i in (2, 7)))
        for name in ("dpo", "ppo", "vapo"):
            out = root / name
            args = [
                name,
                "--model",
                str(base),
                "--dataset",
                str(data),
                "--source",
                "json",
                "--no-bf16",
                "--batch-size",
                "2",
                "--lora-r",
                "4",
                "--learning-rate",
                "0.001",
                "--output-dir",
                str(out),
            ]
            if name == "dpo":
                args += ["--loss-type", "hinge", "--grad-accum", "2"]
            else:
                args += [
                    "--reward-model",
                    str(rm),
                    "--max-length",
                    "4",
                    "--max-new-tokens",
                    "6",
                    "--rollouts-per-prompt",
                    "2",
                    "--update-epochs",
                    "1",
                ]
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            app(args=args, standalone_mode=False)
            if device == "cuda" and not torch.cuda.max_memory_allocated():
                raise RuntimeError(f"{name} did not allocate CUDA memory")
            trained = PeftModel.from_pretrained(LlamaForCausalLM.from_pretrained(base), out).merge_and_unload()
            if not all(torch.isfinite(p).all() for p in trained.parameters()):
                raise RuntimeError(f"{name} produced nonfinite weights")
            delta = max(
                (p.detach() - model.get_parameter(k).detach()).abs().max().item()
                for k, p in trained.named_parameters()
            )
            if not delta:
                raise RuntimeError(f"{name} produced no policy change")
            print(f"{name} adapter reload passed, max weight change {delta:.6g}", flush=True)


def main():
    checks.require_branch()
    root = checks.runner.ROOT
    folder = root / "outputs" / datetime.now().strftime("gsm8k-4060-audit-%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    env = checks.runner.environment()
    started = time.monotonic()
    report = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()}
    print("Allow about 4 hours. The previous five-method benchmark alone took 2 h 39 min.", flush=True)
    try:
        for stage, script, args in (
            ("cli", Path(__file__), ["--check-cli"]),
            ("integration", Path(__file__).with_name("run_4060.py"), ["--output", str(folder / "integration")]),
            (
                "benchmark",
                Path(__file__).with_name("run_5_algos_overnight.py"),
                ["--output", str(folder / "benchmark")],
            ),
        ):
            print(f"Starting {stage} after {(time.monotonic() - started) / 60:.1f} minutes", flush=True)
            report[stage] = "failed"
            with (folder / f"{stage}.log").open("w", encoding="utf8") as log:

                def emit(line, log=log):
                    print(line, file=log, flush=True)
                    print(line, flush=True)

                run_live(
                    [sys.executable, "-u", str(script.resolve()), *args],
                    cwd=root,
                    env=env,
                    emit=emit,
                    idle_timeout=1800,
                )
            report[stage] = "passed"
    except Exception:
        traceback.print_exc()
        (folder / "failure.txt").write_text(traceback.format_exc(), encoding="utf8")
        return 1
    finally:
        report["seconds"] = round(time.monotonic() - started, 1)
        (folder / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        checks.package(folder)
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-cli"]:
        check_cli()
    elif len(sys.argv) == 1:
        raise SystemExit(main())
    else:
        raise SystemExit("Usage: python examples/colab/run_4060_audit.py")
