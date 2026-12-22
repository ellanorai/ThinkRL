from pathlib import Path
import runpy

import pytest


pilot = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/colab/benchmark_gsm8k.py"))
grade, select = pilot["grade"], pilot["select"]


@pytest.mark.parametrize("text", [" $1,020.00\nignored", "1020.", "1020"])
def test_numeric_answer(text):
    assert grade(text, "1020")


@pytest.mark.parametrize("text", ["", "10,20", "1020 or 3", "1021", "1020%", "\n1020", "NaN"])
def test_invalid_or_incorrect_answer(text):
    assert not grade(text, "1020")


def test_exclude_entire_test_split_before_sampling():
    train = [{"question": q} for q in ["X!", "  y", "a", "b", "c", "d"]]
    test = [{"question": q} for q in ["x", "Y?"]]
    rows = select(train, test, 2, 1)
    assert rows["excluded_keys"] == 2
    assert sorted(rows["demos"] + rows["train"]) == [2, 3, 4, 5]


def test_cot_grading_and_row_selection():
    runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/colab/benchmark_gsm8k_lora.py"))
    score = runner["grade"]
    assert score("intermediate 42", "42", True) == (0, 0)
    assert score("intermediate 42", "42", False) == (1, 0)
    assert score("#### 4,2", "42", True) == (0, 0)
    assert score("reason\n#### 42.0", "42", True) == (1, 1)
    train = [{"question": q} for q in ["X!", "y", "z"]]
    rows = runner["select_rows"](train, [{"question": "x"}], 2, 1, 42)
    assert sorted(rows["train"]) == [1, 2]


def test_quick_is_subset_of_original_and_training_size_does_not_change_test():
    import random

    select_rows = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/colab/benchmark_gsm8k_lora.py"))[
        "select_rows"
    ]
    train = [{"question": f"train {i}"} for i in range(750)]
    test = [{"question": f"test {i}"} for i in range(300)]
    rng = random.Random(42)
    original_train = rng.sample(list(range(750)), 512)
    original_test = sorted(rng.sample(range(300), 250))
    quick = select_rows(train, test, 8, 8, 42)
    assert quick["train"] == original_train[:8]
    assert set(quick["test"]) <= set(original_test)
    assert select_rows(train, test, 512, 250, 42)["test"] == original_test
    assert select_rows(train, test, 32, 250, 42)["test"] == original_test


def test_two_scores_from_same_completions():
    summarize = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/colab/benchmark_gsm8k_lora.py"))[
        "summarize"
    ]
    data = (["#### 12", "still calculating 23", "#### 10"], ["12", "23", "9"], [22, 3, 14])
    assert summarize(*data, "strict", 1, "BASE")["correct_rows"] == [22]
    assert summarize(*data, "legacy", 1, "BASE")["correct_rows"] == [22, 3]


def test_numeric_rules_and_group_statistics():
    runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/colab/benchmark_gsm8k_lora.py"))
    score = runner["grade"]
    for strict in (True, False):
        for value, target in [("-$5", "-5"), ("$-5", "-5"), (".5", "0.5"), ("1,234.50", "1234.50"), ("42%", "42")]:
            assert score("#### " + value, target, strict) == (1, 1)
        assert score("#### 1,2,3", "123", strict) == (0, 0)
        assert score("#### 42\n#### 43", "42", strict) == (0, 1)
        assert score("#### abc\n42", "42", strict) == (0, 0)
    assert score("On 2024-01-05", "-5") == (0, 0)
    assert score("incorrect 1,2,3", "3") == (0, 0)
    assert score("Final $-5.", "-5") == (1, 0)
    stats = dict(groups=0, mixed_groups=0)
    runner["update_groups"](stats, [1, 1, 0, 0, 1, 0], 2)
    assert stats == dict(groups=3, mixed_groups=1)
