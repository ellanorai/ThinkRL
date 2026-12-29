"""Validate every shipped YAML file with the ThinkRL configuration loader."""

from pathlib import Path

import pytest
import yaml

from thinkrl.config.base import ThinkRLConfig


CONFIG_ROOT = Path(__file__).resolve().parents[2] / "configs"
YAML_FILES = sorted(CONFIG_ROOT.rglob("*.yaml"))


def _relative(path):
    return path.relative_to(CONFIG_ROOT).as_posix()


def test_shipped_configs_exist():
    assert YAML_FILES, f"no YAML files found under {CONFIG_ROOT}"


@pytest.mark.parametrize("path", YAML_FILES, ids=_relative)
def test_shipped_config_is_not_a_zero_byte_file(path):
    assert path.stat().st_size > 0, f"{path.name} is empty, so it cannot configure anything"


@pytest.mark.parametrize("path", YAML_FILES, ids=_relative)
def test_shipped_config_loads_through_the_real_loader(path):
    assert ThinkRLConfig.from_yaml(path) is not None


@pytest.mark.parametrize("path", YAML_FILES, ids=_relative)
def test_shipped_config_uses_known_sections(path):
    known = {"cli", "model", "algorithm", "distributed", "data", "logging", "peft"}
    data = yaml.safe_load(path.read_text())

    assert isinstance(data, dict), f"{path.name} did not parse into a mapping"
    unknown = set(data) - known
    assert not unknown, f"{path.name} has sections the loader ignores: {sorted(unknown)}"
