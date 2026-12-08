"""Help text and lightweight helpers shared by the training commands."""

from __future__ import annotations

import inspect
import re
import textwrap

import typer
from typer.core import TyperCommand, TyperGroup


# PEFT's names for LoRA initialisations ('default' maps to PEFT's own default, True). This
# listed 'garbage', which PEFT rejects once the base model has loaded, and an unescaped
# 'pissa_niter_[n]', which Rich renders as 'pissa_niter_' (it reads [n] as markup).
LORA_INIT_HELP = "LoRA init type: 'default', 'gaussian', 'pissa', 'pissa_niter_\\[n]' (n = SVD iterations)"

TRUST_REMOTE_CODE_HELP = "Allow executing custom model code from the model repository"

PRECISION_CHOICES = ("auto", "bf16", "fp16", "fp32")
PRECISION_HELP = "Training precision: 'auto', 'bf16', 'fp16', or 'fp32' (default: auto)"

# Named system prompts for --system-prompt. "math" was grpo's default, applied to every
# dataset, so code or chat prompts were told to solve a math problem inside <answer> tags.
# It is now opt-in. examples/rewards/reward_config.py scores exactly this format.
SYSTEM_PROMPT_PRESETS = {
    "math": (
        "You are a helpful arithmetic reasoning assistant. Your task is to solve the given math problem. "
        "You must think step-by-step and write out your complete train of thought inside <think></think> "
        "tags. After you have finished thinking, you must provide your final numerical answer enclosed "
        "exactly inside <answer></answer> tags."
    ),
}

SYSTEM_PROMPT_HELP = (
    "System prompt prepended to each prompt, or a preset name: 'math' asks for <think>/<answer> "
    "formatted solutions. Default: none"
)


def resolve_system_prompt(value: str | None) -> str | None:
    """A preset name becomes its text; anything else is used verbatim."""
    if value is None:
        return None
    return SYSTEM_PROMPT_PRESETS.get(value, value)


def resolve_precision(
    precision: str | None = None,
    bf16: bool | None = None,
    fp16: bool | None = None,
) -> tuple[str, bool, bool]:
    """Resolve ``--precision`` and legacy ``--bf16``/``--fp16`` flags to ``(mode, use_bf16, use_fp16)``.

    ``mode`` is always one of ``"bf16"``, ``"fp16"``, or ``"fp32"`` (``"auto"`` is resolved
    against the local hardware: BF16 on Ampere+, FP16 AMP on Volta/Turing, FP32 otherwise).
    """
    import torch

    legacy_given = bf16 is not None or fp16 is not None
    if precision is not None:
        mode = precision.strip().lower()
        if mode not in PRECISION_CHOICES:
            typer.echo(
                f"Error: --precision={precision!r} must be one of {PRECISION_CHOICES}.",
                err=True,
            )
            raise typer.Exit(1)
        if legacy_given:
            typer.echo(
                "Error: pass either --precision or --bf16/--fp16, not both.",
                err=True,
            )
            raise typer.Exit(1)
    elif fp16 is True:
        if bf16 is True:
            typer.echo("Note: Both --bf16 and --fp16 requested. Prioritizing fp16.")
        mode = "fp16"
    elif bf16 is True:
        mode = "bf16"
    elif bf16 is False or fp16 is False:
        mode = "fp32"
    else:
        mode = "auto"

    if mode == "auto":
        if torch.cuda.is_available():
            if torch.cuda.is_bf16_supported():
                mode = "bf16"
            elif torch.cuda.get_device_capability()[0] >= 7:
                mode = "fp16"
            else:
                mode = "fp32"
        else:
            mode = "fp32"
    elif mode == "bf16" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        typer.echo(
            "Warning: bf16 requested, but this CUDA device does not natively support bfloat16; "
            "consider --precision fp16 or --precision auto.",
            err=True,
        )

    return mode, mode == "bf16", mode == "fp16"


# Section headings for --help, shared by every command so they all read the same: first
# letter capital, the rest lowercase. An
# option goes under its `rich_help_panel` if it names one, else under SECTION_OF_FLAG's
# entry for its flag, else under the command's own algorithm section (its `beta`, `--mode`,
# `--group-size` and the like).
CORE_PANEL = "Core"
MODEL_PANEL = "Model"
DATA_PANEL = "Data"
GENERATION_PANEL = "Generation"
OPTIMIZATION_PANEL = "Optimization"
MEMORY_PANEL = "Memory"
VLLM_PANEL = "Vllm"
LOGGING_PANEL = "Logging"
CHECKPOINTING_PANEL = "Checkpointing"
EVALUATION_PANEL = "Evaluation"
MISC_PANEL = "Misc"
OPTIONS_PANEL = "Options"

# The algorithm section's title, per command. A command not listed here (train, generate,
# merge, info) is a utility with a handful of options, listed under one "Options:" heading.
ALGORITHM_TITLES = {
    "sft": "Sft",
    "dpo": "Dpo",
    "grpo": "Grpo",
    "ppo": "Ppo",
    "dapo": "Dapo",
    "vapo": "Vapo",
    "prime": "Prime",
    "dr-grpo": "Dr. grpo",
    "star": "Star",
    "kto": "Kto",
    "reward": "Reward model",
    "orpo": "Orpo",
    "reinforce-pp": "Reinforce_pp",
}

SECTION_OF_FLAG = {
    **dict.fromkeys(["--model", "--dataset", "--reward-fn", "--remote-rm-url", "--reward-model"], CORE_PANEL),
    **dict.fromkeys(
        ["--ref-model", "--value-model", "--prm-model", "--precision", "--bf16", "--trust-remote-code"], MODEL_PANEL
    ),
    **dict.fromkeys(
        [
            "--source",
            "--dataset-config",
            "--dataset-split",
            "--prompt-column",
            "--response-column",
            "--chosen-column",
            "--rejected-column",
            "--target-column",
            "--max-samples",
            "--max-length",
            "--max-seq-length",
            "--packing",
            "--system-prompt",
            "--chat-template",
            "--seed",
        ],
        DATA_PANEL,
    ),
    **dict.fromkeys(["--max-new-tokens", "--temperature"], GENERATION_PANEL),
    **dict.fromkeys(
        [
            "--learning-rate",
            "--value-lr",
            "--prm-lr",
            "--batch-size",
            "--gradient-accumulation-steps",
            "--grad-accum",
        ],
        OPTIMIZATION_PANEL,
    ),
    **dict.fromkeys(
        [
            "--lora-r",
            "--lora-alpha",
            "--lora-init",
            "--load-in-4bit",
            "--flash-attn",
            "--gradient-checkpointing",
            "--deepspeed",
        ],
        MEMORY_PANEL,
    ),
    **dict.fromkeys(["--use-vllm", "--vllm-url", "--vllm-group-port", "--vllm-sync-world-size"], VLLM_PANEL),
    **dict.fromkeys(["--logging-backend", "--wandb-project", "--inspect-every"], LOGGING_PANEL),
    **dict.fromkeys(
        ["--output-dir", "--save-every", "--max-checkpoints", "--resume", "--push-to-hub"], CHECKPOINTING_PANEL
    ),
    **dict.fromkeys(["--eval-split", "--eval-every", "--eval-max-samples"], EVALUATION_PANEL),
    **dict.fromkeys(["--dry-run", "--help"], MISC_PANEL),
}


_FLAG_RANK = {flag: rank for rank, flag in enumerate(SECTION_OF_FLAG)}


def section_order(algorithm_title: str) -> list[str]:
    """The order sections appear in, with the command's algorithm section fourth."""
    return [
        CORE_PANEL,
        MODEL_PANEL,
        DATA_PANEL,
        algorithm_title,
        GENERATION_PANEL,
        OPTIMIZATION_PANEL,
        MEMORY_PANEL,
        VLLM_PANEL,
        LOGGING_PANEL,
        CHECKPOINTING_PANEL,
        EVALUATION_PANEL,
        MISC_PANEL,
    ]


_LONG_FLAG = re.compile(r"(?<![\w-])--([a-z])")


def capitalise_flags(text: str) -> str:
    """Show long flags with a capital first letter: --model -> --Model, --no-bf16 -> --No-bf16."""
    return _LONG_FLAG.sub(lambda m: "--" + m.group(1).upper(), text)


class _CapitalisedFlags:
    """Flags shown as --Model in help, and accepted in any case when typed.

    Typing is matched case-insensitively (Click's token_normalize_func), so --Model and
    --model both work and existing command lines keep working. No two options of a
    command differ only by case, so nothing becomes ambiguous.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.context_settings.setdefault("token_normalize_func", str.lower)  # type: ignore[attr-defined]

    def format_help(self, ctx, formatter):
        start = len(formatter.buffer)
        super().format_help(ctx, formatter)  # type: ignore[misc]
        formatter.buffer[start:] = [capitalise_flags("".join(formatter.buffer[start:]))]


class UmbrellaHelpGroup(_CapitalisedFlags, TyperGroup):
    """The top-level `thinkrl` group: flags shown and matched as its commands' are."""


class UmbrellaHelpCommand(_CapitalisedFlags, TyperCommand):
    """Plain-text help grouped under section headings ("Core:", "Model:", ...), without Rich boxes.

    Every command uses this, so all of them read the same: the same sections in the same
    order, one aligned description column. The headings are titles, not flags: options
    are typed as they are, e.g. `-g 8`.
    """

    #: Widest flag column before a row's description moves to the next line.
    MAX_FLAG_WIDTH = 32

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Typer draws Rich panels (boxes) unless the markup mode is None.
        self.rich_markup_mode = None

    def get_help_option(self, ctx):
        option = super().get_help_option(ctx)
        if option is not None:
            option.rich_help_panel = MISC_PANEL  # type: ignore[attr-defined]
        return option

    def _section(self, param, algorithm_title: str | None) -> str:
        if algorithm_title is None:
            return OPTIONS_PANEL
        panel = getattr(param, "rich_help_panel", None)
        if panel:
            return panel
        for flag in param.opts:
            if flag in SECTION_OF_FLAG:
                return SECTION_OF_FLAG[flag]
        return algorithm_title

    def format_help_text(self, ctx, formatter):
        """The docstring's prose re-wrapped, then its Example block as a heading of its own.

        "Example:" sits flush left like the option headings, its commands indented under it
        as options are, line for line as written.
        """
        text = inspect.cleandoc(self.help or "").partition("\f")[0]
        lines = [line for line in text.splitlines() if line.strip() != "\b"]
        example_at = next((i for i, line in enumerate(lines) if re.match(r"^Examples?:\s*$", line)), len(lines))
        prose = "\n".join(lines[:example_at]).strip()
        if prose:
            formatter.write_paragraph()
            with formatter.indentation():
                formatter.write_text(prose)
        example = [line for line in lines[example_at + 1 :] if line.strip()]
        if example:
            margin = min(len(line) - len(line.lstrip()) for line in example)
            formatter.write_paragraph()
            formatter.write(f"{lines[example_at].strip()}\n")
            for line in example:
                formatter.write(f"  {line[margin:]}\n")

    def _rank(self, param, section: str, algorithm_title: str | None) -> int:
        if algorithm_title is None or section == algorithm_title:
            return 0  # stable sort: signature order
        for flag in param.opts:
            if flag in _FLAG_RANK:
                return _FLAG_RANK[flag]
        return len(_FLAG_RANK)

    def format_options(self, ctx, formatter):
        algorithm_title = ALGORITHM_TITLES.get(ctx.info_name or self.name or "")
        ranked: dict[str, list[tuple[int, str, str]]] = {}
        for param in self.get_params(ctx):
            record = param.get_help_record(ctx)
            if record is None:
                continue
            flags, text = record
            # A boolean flag's default names one of its own flags: shown as the flag is.
            default = re.search(r"\[default: ([a-z][\w-]*)\]", text)
            if default and f"--{default.group(1)}" in re.split(r"[\s,/]+", flags):
                text = text.replace(default.group(0), f"[default: {default.group(1).capitalize()}]")
            section = self._section(param, algorithm_title)
            # Help strings escape "[" for Rich (e.g. 'pissa_niter_\\[n]'); plain text shows it raw.
            ranked.setdefault(section, []).append((self._rank(param, section, algorithm_title), flags, text.replace("\\[", "[")))
        # Shared sections list their flags in one fixed order (SECTION_OF_FLAG's), so a flag
        # sits in the same place in every command; the algorithm section keeps signature order.
        groups: dict[str, list[tuple[str, str]]] = {
            section: [(flags, text) for _, flags, text in sorted(rows, key=lambda row: row[0])]
            for section, rows in ranked.items()
        }
        if algorithm_title is not None:
            order = section_order(algorithm_title)
            groups = dict(sorted(groups.items(), key=lambda item: order.index(item[0]) if item[0] in order else len(order)))
        if not groups:
            return

        indent = 2
        # One column for every heading, so descriptions line up down the whole page.
        widest = max(len(flags) for records in groups.values() for flags, _ in records)
        column = min(widest, self.MAX_FLAG_WIDTH) + 2
        text_width = max(formatter.width - indent - column, 30)

        for heading, records in groups.items():
            formatter.write_paragraph()
            formatter.write(f"{heading}:\n")
            for flags, text in records:
                # Never split a default such as 'no-trust-remote-code' at a hyphen, nor
                # "[default:" from its value (a NUL holds that space through the wrap).
                text = text.replace("[default: ", "[default:\0")
                lines = textwrap.wrap(text, text_width, break_on_hyphens=False, break_long_words=False) or [""]
                lines = [line.replace("\0", " ") for line in lines]
                if len(flags) <= column - 2:
                    formatter.write(f"{' ' * indent}{flags.ljust(column)}{lines[0]}\n".rstrip() + "\n")
                    lines = lines[1:]
                else:
                    formatter.write(f"{' ' * indent}{flags}\n")
                for line in lines:
                    formatter.write(f"{' ' * (indent + column)}{line}\n")
