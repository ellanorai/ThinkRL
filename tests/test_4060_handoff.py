import csv
import json
from pathlib import Path
from zipfile import ZipFile

import pytest


@pytest.mark.parametrize("broken", [False, True])
@pytest.mark.parametrize("benchmark", [False, True])
def test_handoff_offline(tmp_path, monkeypatch, broken, benchmark):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/colab"))
    from dataclasses import replace
    import hashlib

    import run_4060 as job

    profile = job.BENCHMARK if benchmark else job.CHECK
    rows = {"train": list(range(profile.train)), "test": list(range(profile.test))}
    profile = replace(profile, rows=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())

    def simulated_checks(command, **kwargs):
        if "--preflight" in command:
            assert ("--benchmark" in command) == benchmark
            return
        assert command[command.index("--methods") + 1 :] == list(job.JOBS)
        results = {name: {"weight_delta": 0.001} for name in job.JOBS}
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
assert [option(k) for k in ("--train-size","--eval-size","--group-size","--scoring")]==["{profile.train}","{profile.test}","2","legacy"]
assert ("--fresh-test" in sys.argv)=={benchmark}
if {benchmark}: assert option("--eval-max-new-tokens")=="384"
assert option("--reward-profile")=="two-to-one"
rule = "preference_pairs" if name in ("dpo","ipo","orpo") else "correct_only_v2" if name=="prime" else "two_to_one"
if {broken} and name=="gspo":
    raise RuntimeError("mock training failure")
folder=Path(option("--output"))
folder.mkdir()
report={{"algorithm":name,"hyperparams":dict(train_size={profile.train},max_new_tokens=256,eval_max_new_tokens=384,reward_rule=rule, format_bonus=int(rule=="two_to_one"), ranker="training_target"),"model_revision":{job.REVISION!r},"prompt_sha256":{profile.prompts!r},
"training_sampling":dict(temperature=1.,top_k=0,top_p=1.,repetition_penalty=1.),
"base":{{"correct":5,"total":16}},"base_strict":{{"correct":10}},"base_source":{{"gpu":"4060"}},"gpu":"4060",name:{{"correct":7,"total":16,"avg_chars":410}},
"trained_strict":{{"correct":4}},"delta_percentage_points":{{"accuracy":5.6}},
"training":{{"steps":1,"peak_allocated_mib":50,"weights_changed":True,"format_only":0}}}}
report["rows"]={rows!r}
report["scoring"]="legacy"
for key in ("base","base_strict","trained_strict",name):
    report[key]["total"]={profile.test}
    report[key]["correct_rows"]=list(range(report[key]["correct"]))
if name in ("dpo","ipo","orpo"):
    del report["training_sampling"]
if {broken} and name=="prime":
    report["training"]["weights_changed"]=False
if name=="copo":
    del report["training"]["format_only"]
(folder/"results.json").write_text(json.dumps(report))
""")
    assert job.main(profile) == int(broken)
    (archive,) = (tmp_path / "outputs").glob("*.zip")
    with ZipFile(archive) as zipfile:
        rows = list(csv.DictReader(zipfile.read("comparison.csv").decode().splitlines()))
        assert [row["algorithm"] for row in rows] == list(job.JOBS)
        assert len(rows) == 17
        assert job.JOBS[0] == "dr_grpo"
        assert set(job.JOBS) == set(job.runner.METHODS)
        assert rows[0]["change_vs_base_pp"] == ("1.56" if benchmark else "12.5")
        if benchmark:
            assert rows[0]["wins"] == "2" and rows[0]["losses"] == "0"
            assert float(rows[0]["paired_p"]) == 0.5
            assert float(rows[0]["bonferroni_p"]) == 1.0
        by_name = {row["algorithm"]: row for row in rows}
        assert by_name["copo"]["status"] == "ok"
        assert by_name["copo"]["format_only_rewards"] == ""
        assert by_name["prime"]["reward_rule"] == "correct_only_v2"
        assert by_name["ipo"]["reward_rule"] == "preference_pairs"
        assert rows[-1]["status"] == "ok"
        for name in job.JOBS:
            if not broken or name not in {"grpo", "gspo"}:
                assert f"jobs/{name}/results.json" in zipfile.namelist()
        assert "jobs/summary.csv" in zipfile.namelist()
        assert ("incomplete.txt" in zipfile.namelist()) == broken
        if broken:
            assert by_name["prime"]["status"] == "no update"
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


def test_benchmark_is_disjoint_and_reproducible(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/colab"))
    from benchmark_gsm8k_lora import norm_key, select_rows

    data = [{"question": f"Q {i}"} for i in range(1400)]
    data.extend([{"question": "q 1!"}, {"question": "Q 500?"}])
    train = [{"question": f"T {i}"} for i in range(600)] + data[:40]
    original = select_rows(train, data, 128, 250, 42)
    fresh = select_rows(train, data, 64, 128, 42, fresh_test=True)
    assert fresh == select_rows(train, data, 64, 128, 42, fresh_test=True)
    assert fresh["train"] == original["train"][:64]

    def keys(rows):
        return {norm_key(data[i]["question"]) for i in rows["test"]}

    assert len(keys(fresh)) == 128
    assert not keys(fresh) & keys(original)
    assert max(fresh["train"]) < 600


def test_paired_gains_use_question_ids(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/colab"))
    from run_4060 import paired_changes

    def score(rows):
        return dict(correct=len(rows), correct_rows=rows)

    assert paired_changes(score([0, 1]), score([1, 2]), range(3)) == (1, 1, 1)
    assert paired_changes(score([]), score([]), range(3)) == (0, 0, 1)
    assert paired_changes(score([]), score(range(10)), range(10)) == (10, 0, 2 / 1024)
    with pytest.raises(ValueError):
        paired_changes(score([5]), score([1]), range(3))


@pytest.mark.parametrize("fail_at", [None, "cli", "integration", "benchmark"])
def test_audit_gate(tmp_path, monkeypatch, fail_at):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/colab"))
    import run_4060_audit as audit

    monkeypatch.setattr(audit.checks.runner, "ROOT", tmp_path)
    monkeypatch.setattr(audit.checks, "require_branch", lambda: None)
    monkeypatch.setattr(audit.subprocess, "check_output", lambda *a, **kw: "commit")
    stages = []

    def simulate(command, emit, **kwargs):
        stage = "cli" if "--check-cli" in command else Path(command[-1]).name
        stages.append(stage)
        emit(stage)
        if stage == fail_at:
            raise RuntimeError(stage)

    monkeypatch.setattr(audit, "run_live", simulate)
    assert audit.main() == int(bool(fail_at))
    expected = ["cli", "integration", "benchmark"]
    assert stages == (expected[: expected.index(fail_at) + 1] if fail_at else expected)
    with ZipFile(next((tmp_path / "outputs").glob("*.zip"))) as bundle:
        assert bundle.testzip() is None
        report = json.loads(bundle.read("audit.json"))
        assert report["commit"] == "commit"
        assert report[stages[-1]] == ("failed" if fail_at else "passed")
