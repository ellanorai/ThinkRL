"""Every command's --help reads the same: plain text, no Rich boxes, the options of a
training command grouped under the same section headings in the same order, one aligned
description column.

The grouping is presentation only: the same flags, names and defaults. grpo and
reinforce-pp are checked flag by flag against the layout they were given.
"""

import re
import shlex

import pytest
import typer
from typer.testing import CliRunner

from thinkrl.cli.main import app
from thinkrl.cli.options import ALGORITHM_TITLES, section_order


runner = CliRunner()

UMBRELLAS = {
    "Core": ["--model", "--dataset", "--reward-fn", "--remote-rm-url"],
    "Model": ["--ref-model", "--precision", "--trust-remote-code"],
    "Data": [
        "--source",
        "--dataset-config",
        "--dataset-split",
        "--prompt-column",
        "--target-column",
        "--max-samples",
        "--max-length",
        "--system-prompt",
        "--chat-template",
        "--seed",
    ],
    "Grpo": [
        "--group-size",
        "--clip-epsilon",
        "--kl-coeff",
        "--updates-per-rollout",
        "--num-train-epochs",
        "--max-steps",
    ],
    "Generation": ["--max-new-tokens"],
    "Optimization": ["--learning-rate", "--batch-size"],
    "Memory": [
        "--lora-r",
        "--lora-alpha",
        "--lora-init",
        "--load-in-4bit",
        "--flash-attn",
        "--gradient-checkpointing",
    ],
    "Vllm": ["--use-vllm", "--vllm-url", "--vllm-group-port", "--vllm-sync-world-size"],
    "Logging": ["--logging-backend", "--wandb-project", "--inspect-every"],
    "Checkpointing": ["--output-dir", "--save-every", "--max-checkpoints"],
    "Evaluation": ["--eval-split", "--eval-every", "--eval-max-samples"],
    "Misc": ["--dry-run", "--help"],
}


RPP_UMBRELLAS = {
    "Core": ["--model", "--dataset", "--reward-fn", "--remote-rm-url"],
    "Model": ["--ref-model", "--precision", "--trust-remote-code"],
    "Data": UMBRELLAS["Data"],
    "Reinforce_pp": [
        "--mode",
        "--group-size",
        "--clip-epsilon",
        "--entropy-coeff",
        "--kl-coeff",
        "--updates-per-rollout",
        "--num-train-epochs",
        "--max-steps",
    ],
    "Generation": ["--max-new-tokens"],
    "Optimization": ["--learning-rate", "--batch-size", "--grad-accum"],
    "Memory": [*UMBRELLAS["Memory"], "--deepspeed"],
    "Vllm": ["--use-vllm", "--vllm-url", "--vllm-group-port", "--vllm-sync-world-size"],
    "Logging": ["--logging-backend", "--wandb-project", "--inspect-every"],
    "Checkpointing": ["--output-dir", "--save-every", "--max-checkpoints"],
    "Evaluation": ["--eval-split", "--eval-every", "--eval-max-samples"],
    "Misc": ["--dry-run", "--help"],
}

COMMANDS = {"grpo": UMBRELLAS, "reinforce-pp": RPP_UMBRELLAS}


def _visible_options(name):
    command = typer.main.get_command(app).commands[name]
    ctx = command.make_context(name, ["--model", "m", "--dataset", "d"], resilient_parsing=True)
    return {p.opts[0]: p for p in command.get_params(ctx) if not getattr(p, "hidden", False)}


@pytest.mark.parametrize("name", list(COMMANDS))
def test_every_visible_option_is_under_its_umbrella(name):
    options = _visible_options(name)
    expected = {flag: umbrella for umbrella, flags in COMMANDS[name].items() for flag in flags}

    assert set(options) == set(expected)
    for flag, param in options.items():
        assert param.rich_help_panel == expected[flag], flag


@pytest.mark.parametrize("name", list(COMMANDS))
def test_help_lists_the_umbrellas_in_order_as_plain_text(name):
    result = runner.invoke(app, [name, "--help"], env={"COLUMNS": "200"})

    assert result.exit_code == 0
    assert [h for h in re.findall(r"^(\S.*):$", result.output, flags=re.MULTILINE) if h != "Example"] == list(COMMANDS[name])
    # No Rich boxes.
    assert not any(ch in result.output for ch in "╭╰│")
    # Escaped for Rich in the source, shown plainly here.
    assert "pissa_niter_[n]" in result.output


ALL_COMMANDS = sorted(typer.main.get_command(app).commands)
TRAINING = sorted(ALGORITHM_TITLES)


@pytest.mark.parametrize("name", ALL_COMMANDS)
def test_descriptions_share_one_column_and_defaults_stay_whole(name):
    result = runner.invoke(app, [name, "--help"], env={"COLUMNS": "100"})
    start = result.output.index("\nCore:" if name in ALGORITHM_TITLES else "\nOptions:")
    options = result.output[start:]

    starts = set()
    for line in options.splitlines():
        if line.startswith("  -"):
            match = re.match(r"  (\S.*?\S)  +(\S)", line)
            if match:
                starts.add(match.start(2))
        elif line.startswith("   "):
            starts.add(len(line) - len(line.lstrip()))
    assert len(starts) == 1, starts
    # A default is never split from its value, nor a word at a hyphen (a spaced minus sign,
    # as in vapo's "lambda = 1 - 1/(...)", may end a line).
    assert not re.search(r"\[default:$", options, flags=re.MULTILINE)
    assert not re.search(r"\w-$", options, flags=re.MULTILINE)


@pytest.mark.parametrize("name", ALL_COMMANDS + [None])
def test_no_help_page_has_boxes(name):
    result = runner.invoke(app, [name, "--help"] if name else ["--help"], env={"COLUMNS": "100"})

    assert result.exit_code == 0
    assert not any(ch in result.output for ch in "╭╰│")


@pytest.mark.parametrize("name", TRAINING)
def test_every_training_command_uses_the_same_sections_in_the_same_order(name):
    result = runner.invoke(app, [name, "--help"], env={"COLUMNS": "100"})
    # The option sections, after the usage line, the description and the Example heading.
    headings = [h for h in re.findall(r"^(\S.*):$", result.output, flags=re.MULTILINE) if h != "Example"]
    order = section_order(ALGORITHM_TITLES[name])

    assert headings[0] == "Core"
    assert headings[-1] == "Misc"
    assert all(h in order for h in headings), headings
    assert headings == sorted(headings, key=order.index)


def test_a_shared_flag_sits_in_the_same_place_in_every_command():
    """--source comes before --dataset-split under Data whatever order the code declares them."""
    for name in TRAINING:
        output = runner.invoke(app, [name, "--help"], env={"COLUMNS": "100"}).output
        if "--Source" in output and "--Dataset-split" in output:
            assert output.index("--Source") < output.index("--Dataset-split"), name


@pytest.mark.parametrize("name", ALL_COMMANDS)
def test_examples_are_printed_as_written(name):
    """Plain help re-wraps paragraphs; an Example block must keep one command per line."""
    output = runner.invoke(app, [name, "--help"], env={"COLUMNS": "100"}).output
    if "Example:" not in output:
        pytest.skip("no example")
    assert re.search(r"^Example:$", output, flags=re.MULTILINE), "Example: is a flush-left heading"
    first = output.split("\nExample:\n", 1)[1].splitlines()[0]
    assert first.startswith("  thinkrl "), first


@pytest.mark.parametrize("name", ALL_COMMANDS)
def test_section_headings_are_capitalised_alike(name):
    """First letter capital, the rest lowercase, for every heading, Example included."""
    output = runner.invoke(app, [name, "--help"], env={"COLUMNS": "100"}).output
    headings = re.findall(r"^(\S.*):$", output, flags=re.MULTILINE)

    assert headings
    assert all(h == h.capitalize() for h in headings), headings


def _example_lines(name):
    output = runner.invoke(app, [name, "--help"], env={"COLUMNS": "100"}).output
    if "\nExample:\n" not in output:
        return []
    block = output.split("\nExample:\n", 1)[1].split("\n\n", 1)[0]
    return [line.strip().rstrip("\\").strip() for line in block.splitlines() if line.strip()]


def _commands_in(lines):
    """Example lines joined into commands: a line starting with `thinkrl` begins a new one."""
    commands: list[list[str]] = []
    for line in lines:
        if line.startswith("thinkrl "):
            commands.append([])
        commands[-1].append(line)
    return commands


@pytest.mark.parametrize("name", TRAINING)
def test_examples_list_flags_in_section_order(name):
    """An example reads like the help below it: Core flags first, then Model, Data, ..."""
    command = typer.main.get_command(app).commands[name]
    ctx = command.make_context(name, ["--model", "m", "--dataset", "d"], resilient_parsing=True)
    title = ALGORITHM_TITLES[name]
    order = section_order(title)
    section_of = {opt: command._section(p, title) for p in command.get_params(ctx) for opt in p.opts}

    lines = _example_lines(name)
    if not lines:
        pytest.skip("no example")
    for example in _commands_in(lines):
        flags = [tok.lower() for line in example for tok in shlex.split(line) if tok.startswith("-")]
        positions = [order.index(section_of[flag]) for flag in flags]
        assert positions == sorted(positions), (example, flags)
        # A multi-line example gives each section its own line.
        if len(example) > 1:
            for line in example[1:]:
                sections = {section_of[tok.lower()] for tok in shlex.split(line) if tok.startswith("-")}
                assert len(sections) == 1, line


@pytest.mark.parametrize("name", ALL_COMMANDS)
def test_examples_are_valid_command_lines(name):
    command = typer.main.get_command(app).commands[name]
    for example in _commands_in(_example_lines(name)):
        args = shlex.split(" ".join(example))[2:]  # drop "thinkrl <name>"
        command.make_context(name, args)  # raises on an unknown flag or a missing value


@pytest.mark.parametrize("name", ALL_COMMANDS + [None])
def test_long_flags_are_shown_with_a_capital_first_letter(name):
    """--Model, not --model: in the option list, the descriptions and the examples."""
    output = runner.invoke(app, [name, "--help"] if name else ["--help"], env={"COLUMNS": "100"}).output

    assert re.search(r"--[A-Z]", output)
    assert not re.search(r"(?<![\w-])--[a-z]", output), re.findall(r".*(?<![\w-])--[a-z].*", output)
    assert "[default: no-" not in output


@pytest.mark.parametrize("spelling", ["--model", "--Model", "--MODEL"])
def test_flags_are_accepted_in_any_case(spelling):
    command = typer.main.get_command(app).commands["grpo"]
    ctx = command.make_context("grpo", [spelling, "gpt2", "--Dataset", "d", "--No-flash-attn", "--LR=1e-5"])

    assert ctx.params["model"] == "gpt2"
    assert ctx.params["use_flash_attention"] is False
    assert ctx.params["learning_rate"] == 1e-5


def test_the_top_level_flags_are_accepted_in_any_case():
    assert runner.invoke(app, ["--Version"]).exit_code == 0
    assert runner.invoke(app, ["GRPO", "--Help"]).exit_code == 0


def test_values_keep_their_case():
    """Only flag names are matched case-insensitively; a model id is passed through as typed."""
    command = typer.main.get_command(app).commands["grpo"]
    ctx = command.make_context("grpo", ["--Model", "Qwen/Qwen2.5-0.5B", "--Dataset", "openai/GSM8K"])

    assert ctx.params["model"] == "Qwen/Qwen2.5-0.5B"
    assert ctx.params["dataset"] == "openai/GSM8K"
