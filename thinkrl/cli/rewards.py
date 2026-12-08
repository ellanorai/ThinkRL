"""
Reward sources shared by the RL commands.

Every RL command used to fall back to a placeholder reward when none was given, most of
them the completion's character length, announced by one warning line. A run on that
trains the model to write more while looking configured, so a reward is now required:
exactly one source, checked before any model is loaded.
"""

from collections.abc import Callable
import importlib.util
import sys
from typing import Any

import typer


REWARD_FN_HELP = "Reward function as path/to/module.py:func_name (func_name defaults to reward_fn)"
REMOTE_RM_HELP = "URL of a reward model server to score completions with, instead of --reward-fn"
TARGET_COLUMN_HELP = "Dataset column passed to the reward function as `targets`"


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def require_one_reward_source(**sources: Any) -> str:
    """Exit with an error unless exactly one of the given reward sources is set.

    Keyword names are the option names (``reward_fn=...`` stands for ``--reward-fn``).
    Returns the name of the one that is set. Call it before loading models, so a missing
    reward costs nothing.
    """
    given = [name for name, value in sources.items() if value]
    if not given:
        typer.echo(
            f"Error: no reward. Pass {' or '.join(_flag(n) for n in sources)} "
            "(a reward function is path/to/module.py:func_name).",
            err=True,
        )
        raise typer.Exit(1)
    if len(given) > 1:
        typer.echo(
            f"Error: {' and '.join(_flag(n) for n in given)} were both given. Pass exactly one reward source.",
            err=True,
        )
        raise typer.Exit(1)
    return given[0]


def load_reward_fn(spec: str) -> Callable[..., Any]:
    """Load ``path/to/module.py:func_name`` (``func_name`` defaults to ``reward_fn``)."""
    if ":" in spec:
        module_path, func_name = spec.rsplit(":", 1)
    else:
        module_path, func_name = spec, "reward_fn"

    try:
        module_spec = importlib.util.spec_from_file_location("reward_module", module_path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"could not load a module spec from {module_path}")
        module = importlib.util.module_from_spec(module_spec)
        sys.modules["reward_module"] = module
        module_spec.loader.exec_module(module)
        fn = getattr(module, func_name)
    except Exception as e:
        typer.echo(f"Error loading reward function: {e}", err=True)
        raise typer.Exit(1) from e

    typer.echo(f"Loaded reward function '{func_name}' from {module_path}")
    return fn


def build_reward(reward_fn: str | None = None, remote_rm_url: str | None = None) -> Callable[..., Any]:
    """The reward callable for whichever source `require_one_reward_source` accepted."""
    if remote_rm_url:
        # thinkrl/utils/remote_rm_utils.py implemented this and nothing reached it (#129).
        from thinkrl.rewards import RemoteRewardScorer

        typer.echo(f"Scoring with remote reward model at {remote_rm_url}")
        return RemoteRewardScorer(remote_urls=remote_rm_url)
    if not reward_fn:
        raise ValueError("build_reward needs reward_fn or remote_rm_url")
    return load_reward_fn(reward_fn)
