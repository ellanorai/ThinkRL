"""Translate YAML keys to the CLI options supported by the selected command."""

import typer


def training_args(app, name, cfg, supplied):
    command = typer.main.get_command(app).commands[name]
    flags = {opt[2:]: param for param in command.params for opt in param.opts if opt.startswith("--")}
    values = {"model": cfg.model.name_or_path, "dataset": cfg.data.dataset, "output-dir": cfg.logging.output_dir}
    if name in {"grpo", "reinforce-pp", "papo"} or cfg.model.ref_model_name_or_path:
        values["ref-model"] = cfg.model.ref_model_name_or_path or cfg.model.name_or_path
    if "dtype" in (supplied.get("model") or {}):
        if cfg.model.dtype not in {"float32", "bfloat16"}:
            raise typer.BadParameter("Use float32 or bfloat16 for CLI training")
        values["bf16"] = cfg.model.dtype == "bfloat16"
    if cfg.peft and cfg.peft.enabled:
        values["lora-r"] = cfg.peft.r
    aliases = {
        "micro_batch_size": "batch-size",
        "gradient_accumulation_steps": "grad-accum",
        "max_response_length": "max-new-tokens",
        "max_prompt_length": "max-length",
        "n_epochs": "update-epochs",
        "policy_clip": "clip-range",
        "clip_epsilon": "clip-range",
        "baseline_type": "baseline",
        "apply_chat_template": "chat-template",
        "use_vllm": "vllm" if name == "kto" else "use-vllm",
        "beta": "beta" if "beta" in flags else "kl-coeff",
    }
    for section in ("model", "distributed", "data", "algorithm"):
        for key, value in (supplied.get(section) or {}).items():
            if key in {"name", "name_or_path", "ref_model_name_or_path", "dtype", "dataset"} or value is None:
                continue
            flag = aliases.get(key, key.replace("_", "-"))
            if flag in flags:
                values[flag] = value
            elif section == "algorithm":
                raise typer.BadParameter(f"thinkrl {name} does not support algorithm.{key}. See thinkrl {name} --help")
            else:
                typer.echo(f"Warning: thinkrl {name} does not apply {section}.{key}", err=True)
    for key, value in cfg.cli.items():
        flag = key.replace("_", "-")
        if flag not in flags:
            raise typer.BadParameter(f"Unknown cli.{key} for thinkrl {name}")
        values[flag] = value
    if (
        "reward-fn" in flags
        and name not in {"kto", "star"}
        and not any(values.get(key) for key in ("reward-fn", "reward-model", "remote-rm-url"))
    ):
        raise typer.BadParameter("Set cli.reward_fn to a trusted Python file or supply a reward model if supported")
    args = [name]
    for key, value in values.items():
        if key not in flags:
            raise typer.BadParameter(f"thinkrl {name} does not accept --{key}")
        param = flags[key]
        if param.is_flag:
            if not isinstance(value, bool):
                raise typer.BadParameter(f"--{key} requires true or false")
            if value:
                args.append("--" + key)
            elif param.secondary_opts:
                args.append(param.secondary_opts[0])
            elif param.default:
                raise typer.BadParameter(f"--{key} cannot be disabled")
        else:
            args.extend(["--" + key, str(value)])
    return args
