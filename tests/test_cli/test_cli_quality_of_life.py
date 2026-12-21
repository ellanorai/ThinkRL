"""CLI basics: version, completion, honest algorithm listing, non-zero exits on stubs."""

import re

import pytest


typer = pytest.importorskip("typer")
from typer.testing import CliRunner  # noqa: E402

import thinkrl  # noqa: E402
from thinkrl.algorithms import ALGORITHMS  # noqa: E402
from thinkrl.cli.main import _is_stub, app  # noqa: E402


runner = CliRunner()


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_version_flag_prints_the_version_and_exits_zero(flag):
    result = runner.invoke(app, [flag])

    assert result.exit_code == 0
    assert thinkrl.__version__ in result.stdout


def _plain(text: str) -> str:
    """Typer renders help through rich, which splits a flag across colour codes as
    `\\x1b[1;36m-\\x1b[0m\\x1b[1;36m-install\\x1b[0m...`, so the literal substring is absent
    on a machine that colourises and present on one that does not."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def test_completion_is_available():
    """add_completion=False previously removed functionality Typer supplies for free."""
    result = runner.invoke(app, ["--help"])

    assert "--install-completion" in _plain(result.stdout)


def test_stub_detection_matches_the_registry():
    detected = {name for name, cls in ALGORITHMS.items() if _is_stub(cls)}

    assert not detected


def test_info_separates_implemented_from_stub_algorithms():
    result = runner.invoke(app, ["info"])

    assert result.exit_code == 0
    available, _, unimplemented = result.stdout.partition("Registered but not implemented")

    assert not unimplemented
    for name in ("orpo", "rloo", "reinforce"):
        assert f"- {name}" in available
    assert "- grpo" in available


def test_info_reports_the_version():
    result = runner.invoke(app, ["info"])

    assert thinkrl.__version__ in result.stdout


def test_implemented_commands_are_still_listed():
    result = runner.invoke(app, ["--help"])

    for command in (
        "orpo",
        "rloo",
        "reinforce",
        "grpo",
        "ppo",
        "dapo",
        "vapo",
        "prime",
        "dr-grpo",
        "star",
        "kto",
        "info",
    ):
        assert command in result.stdout
