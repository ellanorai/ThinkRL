"""Package the local ThinkRL source and benchmark for one-file upload to Colab."""

import base64
import io
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[2]


def code(source):
    return {
        "cell_type": "code",
        "metadata": {},
        "source": source.splitlines(True),
        "outputs": [],
        "execution_count": None,
    }


def build():
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted((ROOT / "thinkrl").rglob("*.py")):
            bundle.write(path, path.relative_to(ROOT).as_posix())
        for name in (
            "LICENSE",
            "examples/colab/benchmark_dr_grpo.py",
            "examples/colab/benchmark_ipo.py",
            "examples/colab/requirements.txt",
        ):
            bundle.write(ROOT / name, name)

    payload = base64.b64encode(archive.getvalue()).decode("ascii")
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# SmolLM2-135M with ThinkRL IPO and Dr.GRPO\n",
                "Select a GPU runtime. Run all cells. The notebook includes the local ThinkRL source. ",
                "The first cell installs packages in a separate environment. The model and data are public.\n\n",
                "The default run uses 128 training pairs and 100 validation questions from HellaSwag. ",
                "All three evaluations use the same questions and zero examples in the prompt. ",
                "Use this small run to check the training process. ",
                "The last cell downloads both score files. Download the checkpoint folders separately to keep the weights.",
            ],
        },
        code(
            """import base64, io, os, subprocess, sys, tempfile, zipfile
from pathlib import Path

root = Path(tempfile.mkdtemp(dir="/content", prefix="thinkrl-"))
subprocess.run(["nvidia-smi", "-L"], check=True)
python = str(root / "env/bin/python")
subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(root / "env")], check=True)
payload = """
            + repr(payload)
            + """
with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as archive:
    archive.extractall(root)
subprocess.run([python, "-m", "pip", "install", "-q", "-r", "examples/colab/requirements.txt"], cwd=root, check=True)
subprocess.run([python, "-c", "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"], check=True)
print(root)
"""
        ),
        code("""algorithm = "both"  # "ipo", "dr_grpo", or "both"
train_pairs = 128
eval_size = 100
run = Path(tempfile.mkdtemp(dir=root)) / "scores"
print("Output folder", run)
subprocess.run([
    python, "-u", "examples/colab/benchmark_ipo.py",
    "--require-cuda", "--algorithm", algorithm, "--train-pairs", str(train_pairs), "--eval-size", str(eval_size), "--output", str(run)
], cwd=root, env=dict(os.environ, PYTHONPATH=str(root)), check=True)
"""),
        code("""import json
import pandas as pd
from google.colab import files

report = json.loads((run / "results.json").read_text())
rows = {"Base": report["base"]}
for method in ("ipo", "dr_grpo"):
    if method in report:
        rows[method] = report[method]["trained"]
display(pd.DataFrame.from_dict(rows, orient="index")[["acc", "acc_norm"]].style.format("{:.1%}"))

with zipfile.ZipFile(run / "scores.zip", "w") as scores:
    for name in ("base.json", "results.json"):
        scores.write(run / name, name)
files.download(str(run / "scores.zip"))
print("Model folders", list(run.glob("*/checkpoint")))
"""),
    ]
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": cells,
    }
    target = ROOT / "outputs" / "ThinkRL_IPO_DrGRPO.ipynb"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    build()
