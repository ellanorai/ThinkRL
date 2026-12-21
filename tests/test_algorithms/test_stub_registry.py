"""Verify lookup of implemented algorithms and rejection of placeholders."""

import pytest

from thinkrl.algorithms import ALGORITHMS, get_algorithm, is_stub, list_algorithms


def test_all_registered_algorithms_are_available():
    assert all(not is_stub(cls) and get_algorithm(name) is cls for name, cls in ALGORITHMS.items())
    assert set(list_algorithms(include_stubs=False)) == set(ALGORITHMS)


def test_placeholder_is_still_rejected(monkeypatch):
    class Placeholder:
        def __init__(self):
            raise NotImplementedError

    monkeypatch.setitem(ALGORITHMS, "placeholder", Placeholder)
    with pytest.raises(NotImplementedError, match="registered but not implemented"):
        get_algorithm("placeholder")
    assert "placeholder" not in list_algorithms(include_stubs=False)


def test_get_algorithm_still_returns_implemented_algorithms():
    """The guard must not make the registry useless for the ones that work."""
    from thinkrl.algorithms import GRPOAlgorithm

    assert get_algorithm("grpo") is GRPOAlgorithm


def test_unknown_names_still_raise_value_error():
    """A typo and an unimplemented algorithm are different failures."""
    with pytest.raises(ValueError, match="Unknown algorithm"):
        get_algorithm("not_an_algorithm")


def test_the_cli_uses_this_definition_rather_than_its_own():
    """thinkrl/cli/main.py kept a second copy of the same logic; two answers to "which
    algorithms are real" is one more than the codebase can keep consistent."""
    from thinkrl.cli.main import _is_stub

    assert _is_stub is is_stub
