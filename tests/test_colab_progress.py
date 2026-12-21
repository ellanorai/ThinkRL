import os
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


run_live = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/colab/live_progress.py"))["run_live"]


def test_live_lines_before_subprocess_exit(tmp_path, monkeypatch):
    # The child cannot finish until the parent has printed the first update.
    lines = []

    def observe(line, flush):
        assert flush
        lines.append(line)
        if "25/250" in line:
            (tmp_path / "seen").touch()

    monkeypatch.setattr("builtins.print", observe)
    script = """
from pathlib import Path
import time
from tqdm import tqdm
with tqdm(total=250, desc="Training") as progress:
    progress.update(25)
    for _ in range(500):
        if Path("seen").exists():
            break
        time.sleep(0.01)
    else:
        raise RuntimeError("parent did not receive progress")
    progress.set_postfix(loss=1)
    progress.update(1)
    progress.update(224)
"""
    run_live([sys.executable, "-c", script], cwd=tmp_path, env=os.environ)
    assert [line for line in lines if line.startswith("Training")] == [
        "Training  0/250  0% done",
        "Training  25/250  10% done",
        "Training  26/250  10.4% done",
        "Training  250/250  100% done",
    ]


def test_stream_errors_and_propagate_failure(tmp_path, capsys):
    with pytest.raises(subprocess.CalledProcessError) as error:
        run_live([sys.executable, "-c", "import sys; sys.exit('training failed')"], cwd=tmp_path, env=os.environ)
    assert error.value.returncode == 1
    assert "training failed" in capsys.readouterr().out
