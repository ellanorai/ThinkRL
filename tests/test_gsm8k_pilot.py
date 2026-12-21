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
