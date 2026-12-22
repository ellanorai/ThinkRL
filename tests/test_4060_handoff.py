import csv
import json
from pathlib import Path
from zipfile import ZipFile

import pytest


@pytest.mark.parametrize("broken", [False, True])
def test_handoff_offline(tmp_path, monkeypatch, broken):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/colab"))
    import run_4060 as job

    def simulated_checks(command, **kwargs):
        if "--preflight" in command:
            return
        assert command[command.index("--methods") + 1 :] == list(job.PRIOR)
        results = {name: {"weight_delta": 0.001} for name in job.PRIOR}
        if broken:
            results["grpo"] = {"error": "mock failed check"}
        Path(command[command.index("--output") + 1]).write_text(json.dumps({"results": results}))
        if broken:
            raise RuntimeError("mock failed check")

    monkeypatch.setattr(job, "require_branch", lambda: None)
    monkeypatch.setattr(job, "run_live", simulated_checks)
    monkeypatch.setattr(job.runner, "ROOT", tmp_path)
    script = tmp_path / "example.py"
    monkeypatch.setattr(job.runner, "SCRIPT", script)
    script.write_text(f"""
from pathlib import Path
import sys, json
def option(name):
    return sys.argv[sys.argv.index(name)+1]
name=option("--algorithm")
assert option("--model-revision")=={job.REVISION!r}
assert [option(k) for k in ("--train-size","--eval-size","--group-size","--scoring")]==["128","250","2","legacy"]
if {broken} and name=="gspo":
    raise RuntimeError("mock training failure")
folder=Path(option("--output"))
folder.mkdir()
report={{"model_revision":{job.REVISION!r},"prompt_sha256":{job.PROMPT_HASH!r},
"training_sampling":dict(temperature=1.,top_k=0,top_p=1.,repetition_penalty=1.),
"base":{{"correct":87,"total":250}},"base_strict":{{"correct":10}},"base_source":{{"gpu":"4060"}},"gpu":"4060",name:{{"correct":100,"total":250,"avg_chars":410}},
"trained_strict":{{"correct":65}},"delta_percentage_points":{{"accuracy":5.6}},
"training":{{"steps":1,"peak_allocated_mib":50,"weights_changed":True,"format_only":6}}}}
(folder/"results.json").write_text(json.dumps(report))
""")
    assert job.main() == int(broken)
    (archive,) = (tmp_path / "outputs").glob("*.zip")
    with ZipFile(archive) as zipfile:
        rows = list(csv.DictReader(zipfile.read("comparison.csv").decode().splitlines()))
        assert [row["algorithm"] for row in rows] == list(job.PRIOR)
        assert rows[0]["change_vs_old_pp"] == "-0.8"
        assert rows[0]["change_vs_base_pp"] == "5.2"
        assert rows[0]["base_change_vs_3050_pp"] == "0.4"
        assert rows[-1]["status"] == "ok"
        assert "jobs/kto/results.json" in zipfile.namelist()
        assert "jobs/summary.csv" in zipfile.namelist()
        assert ("incomplete.txt" in zipfile.namelist()) == broken
        if broken:
            assert "jobs/logs/grpo.log" not in zipfile.namelist()
            assert "mock training failure" in zipfile.read("jobs/errors.log").decode()


def test_only_launch_from_reviewed_branch(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/colab"))
    import run_4060 as job

    for other in ("main", ""):
        monkeypatch.setattr(job.subprocess, "check_output", lambda *a, other=other, **kw: other)
        with pytest.raises(SystemExit, match="No jobs started"):
            job.require_branch()
    monkeypatch.setattr(job.subprocess, "check_output", lambda *a, **kw: "fix/trainer-audit-colab")
    job.require_branch()
