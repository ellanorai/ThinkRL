import csv
from pathlib import Path


def test_queue_continues_after_subprocess_error(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/colab"))
    import run_overnight as runner

    script = tmp_path / "trainer.py"
    script.write_text("""
import sys,json
from pathlib import Path
name=sys.argv[sys.argv.index("--algorithm")+1]
folder=Path(sys.argv[sys.argv.index("--output")+1])
folder.mkdir()
if name=="ipo":
    raise RuntimeError("simulated failure")
print("THINKRL|1|2|3|Training")
report={"base":{"correct":1},name:{"correct":2,"total":3},"delta_percentage_points":{"accuracy":33.3},
        "training":{"steps":1,"peak_allocated_mib":50,"weights_changed":True}}
(folder/"results.json").write_text(json.dumps(report))
""")
    monkeypatch.setattr(runner, "SCRIPT", script)
    folder = tmp_path / "run"
    assert runner.run_queue(folder, ["ipo", "orpo"], runner.environment()) == 1
    with (folder / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["status"] for r in rows] == ["failed", "ok"]
    assert (folder / "orpo/results.json").exists()
    assert "simulated failure" in (folder / "errors.log").read_text()
    assert "50% done" in (folder / "progress.log").read_text()
