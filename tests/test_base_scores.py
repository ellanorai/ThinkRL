from pathlib import Path

import pytest


@pytest.fixture
def cache(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/colab"))
    import base_scores

    return base_scores


def report():
    return dict(
        model="Qwen",
        model_revision="abc",
        dataset="GSM8K",
        data_revision="123",
        rows={"test": [42, 13]},
        prompt_sha256="test",
        protocol="greedy 256",
        scoring="strict",
        eval_batch_size=4,
        versions={"transformers": "4", "lm_eval": "0.4", "torch": "2.7"},
        gpu="3050",
        algorithm="grpo",
    )


def evaluate():
    return dict(correct=1, total=2, accuracy=0.5, correct_rows=[42], format_rate=0.5, avg_chars=123, eval_seconds=90)


def unexpected():
    pytest.fail("Matching score was not reused")


def test_cross_algorithm_cache(cache, tmp_path):
    session, bundled = tmp_path / "session", tmp_path / "bundled"
    saved = report()
    cache.resolve_base(saved, evaluate, bundled, session, "auto")
    new = dict(report(), algorithm="star")
    cache.resolve_base(new, unexpected, session, bundled, "auto")
    assert new["base_source"] == dict(source="bundled", gpu="3050", torch="2.7")
    cache.resolve_base(new, evaluate, session, bundled, "session")
    assert new["base_source"]["source"] == "fresh"
    cache.resolve_base(new, unexpected, session, bundled, "auto")
    assert new["base_source"]["source"] == "session"
    cache.resolve_base(new, evaluate, session, bundled, "fresh")
    assert new["base_source"]["source"] == "fresh"


@pytest.mark.parametrize(
    "change",
    [
        {"model": "Other"},
        {"gpu": "T4"},
        {"grader_version": 2},
        {"eos_token": "stop"},
        {"versions": dict(report()["versions"], torch="new")},
        {"model_revision": "different"},
        {"data_revision": "new"},
        {"scoring": "legacy"},
        {"rows": {"test": [13, 42]}},
        {"prompt_sha256": "changed"},
        {"protocol": "greedy 64"},
        {"eval_batch_size": 1},
    ],
)
def test_changed_settings_recompute(cache, tmp_path, change):
    cache.save_record(tmp_path, dict(report(), base=evaluate()))
    new = dict(report(), **change)
    cache.resolve_base(new, evaluate, tmp_path, tmp_path, "auto")
    assert new["base_source"]["source"] == "fresh"


def test_broken_cache_and_unversioned_model(cache, tmp_path):
    r = report()
    path = cache.score_path(tmp_path, cache.evaluation_key(r))
    path.write_text("bad json")
    cache.resolve_base(r, evaluate, tmp_path, tmp_path, "auto")
    assert r["base_source"]["source"] == "fresh"
    cache.resolve_base(r, unexpected, tmp_path, tmp_path, "auto")
    assert r["base_source"]["source"] == "session"
    r["model_revision"] = None
    cache.resolve_base(r, evaluate, tmp_path, tmp_path, "auto")
    assert r["base_source"]["source"] == "fresh"
    assert not cache.valid(
        dict(cache.make_record(r), base=dict(evaluate(), correct_rows=[123])), cache.evaluation_key(r)
    )


def test_cached_legacy_run_includes_strict_score(cache, tmp_path):
    saved = report()
    cache.save_record(tmp_path, dict(saved, base=evaluate()))
    legacy = dict(saved, scoring="legacy")
    cache.save_record(tmp_path, dict(legacy, base=evaluate()))
    cache.resolve_base(legacy, unexpected, tmp_path, tmp_path, "session")
    assert legacy["base_strict"] == evaluate()
