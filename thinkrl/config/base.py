"""
Configuration Dataclasses
=========================

Type-safe configuration system with YAML support.

Author: EllanorAI
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
from typing import Any

import torch


# Optional YAML support
try:
    import yaml

    YAML_AVAILABLE = True
except ImportError:
    yaml = None  # type: ignore
    YAML_AVAILABLE = False


logger = logging.getLogger(__name__)


# Fields the configuration accepts and that no code path reads. Each entry is
# (section, field, why). Remove an entry when the field is wired; the accompanying test
# fails if an entry names a field that no longer exists, so the list cannot drift.
UNHONOURED = [
    ("model", "load_in_8bit", "8-bit loading is not implemented; the model loads at full precision"),
    ("model", "bnb_4bit_compute_dtype", "bitsandbytes quantization is not wired into the model loader"),
    ("model", "bnb_4bit_quant_type", "bitsandbytes quantization is not wired into the model loader"),
    ("model", "ref_model_name_or_path", "the reference model is always constructed by the caller"),
    ("model", "share_ref_weights", "reference-weight sharing is not implemented"),
    ("data", "dataset_split", "the split is chosen by the caller building the dataset"),
    ("data", "eval_split", "there is no evaluation loop to consume it"),
    ("data", "eval_batch_size", "there is no evaluation loop to consume it"),
    ("data", "num_workers", "the trainers construct their own DataLoader"),
    ("data", "streaming", "streaming datasets are not implemented"),
    ("logging", "wandb_entity", "wandb.init is called without the entity"),
    ("logging", "wandb_name", "wandb.init is called without the run name"),
    ("logging", "wandb_tags", "wandb.init is called without tags"),
    ("logging", "tensorboard_dir", "the TensorBoard writer uses its own path"),
    ("logging", "eval_every_n_steps", "there is no evaluation loop to schedule"),
    ("logging", "save_every_n_steps", "the trainers take their save interval as an argument"),
    ("logging", "save_total_limit", "checkpoint rotation is configured on CheckpointManager"),
    ("logging", "log_level", "logging is configured through setup_logging, not this field"),
    ("distributed", "backend", "the process group backend is chosen by the launcher"),
    ("distributed", "master_addr", "the address comes from the environment"),
    ("distributed", "master_port", "the port comes from the environment"),
    ("peft", "auto_target_modules", "target-module inference is not implemented"),
]


@dataclass
class ModelConfig:
    """Model configuration."""

    # Model source
    name_or_path: str = "meta-llama/Llama-3.1-8B"

    # Precision
    dtype: str = "bfloat16"  # "float32", "float16", "bfloat16"

    # Optimization
    use_flash_attention: bool = True
    gradient_checkpointing: bool = False

    # Quantization
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"

    # Loading
    # Executes code shipped with the model repository. Off by default; turn it on only
    # for models that require it and sources you trust.
    trust_remote_code: bool = False
    device_map: str = "auto"

    # Reference model
    ref_model_name_or_path: str | None = None
    share_ref_weights: bool = True

    def get_dtype(self) -> torch.dtype:
        """Get torch dtype from string."""
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        return dtype_map.get(self.dtype, torch.bfloat16)


@dataclass
class PeftConfig:
    """PEFT/LoRA configuration."""

    enabled: bool = True
    type: str = "lora"  # "lora", "qlora"

    # LoRA parameters
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: list[str] | None = None
    modules_to_save: list[str] | None = None
    bias: str = "none"

    # Auto-detect architecture
    auto_target_modules: bool = True


@dataclass
class DistributedConfig:
    """Distributed training configuration."""

    # Strategy
    strategy: str = "zero2"  # zero1, zero2, zero3, zero2_offload, zero3_offload
    backend: str = "nccl"

    # Batch sizes
    micro_batch_size: int = 4
    gradient_accumulation_steps: int = 4

    # Offloading
    offload_optimizer: bool = False
    offload_param: bool = False

    # Multi-node
    master_addr: str = "localhost"
    master_port: int = 29500

    # Precision
    bf16: bool = True
    fp16: bool = False


@dataclass
class DataConfig:
    """Data configuration."""

    # Dataset
    dataset: str | None = None
    dataset_split: str = "train"
    eval_dataset: str | None = None
    eval_split: str = "test"

    # Processing
    max_length: int = 2048
    max_prompt_length: int = 1024
    max_response_length: int = 1024

    # Batching
    batch_size: int = 4
    eval_batch_size: int = 8
    num_workers: int = 4

    # Columns
    prompt_column: str = "prompt"
    response_column: str = "response"
    chosen_column: str = "chosen"
    rejected_column: str = "rejected"
    target_column: str = "answer"  # passed to the reward function as `targets`

    # Reward: path/to/module.py:func_name, the form --reward-fn takes. Required to train.
    reward_fn: str | None = None

    # Chat template
    chat_template: str | None = None
    apply_chat_template: bool = True

    # Streaming
    streaming: bool = False
    buffer_size: int = 10000


@dataclass
class LoggingConfig:
    """Logging configuration."""

    # Backends
    backends: list[str] = field(default_factory=lambda: ["console"])

    # W&B
    wandb_project: str = "thinkrl"
    wandb_entity: str | None = None
    wandb_name: str | None = None
    wandb_tags: list[str] = field(default_factory=list)

    # TensorBoard
    tensorboard_dir: str = "./logs/tensorboard"

    # Logging frequency
    log_every_n_steps: int = 10
    eval_every_n_steps: int = 100
    save_every_n_steps: int = 500

    # Output
    output_dir: str = "./outputs"
    save_total_limit: int = 3

    # Verbosity
    log_level: str = "INFO"


@dataclass
class ThinkRLConfig:
    """Root configuration object."""

    model: ModelConfig = field(default_factory=ModelConfig)
    algorithm: Any = None  # Dynamically loaded config (e.g., PPOConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    data: DataConfig = field(default_factory=DataConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    peft: PeftConfig | None = None

    # Training
    max_steps: int = 1000
    eval_steps: int = 100
    save_steps: int = 500
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path) -> ThinkRLConfig:
        """Load configuration from YAML file."""
        if not YAML_AVAILABLE:
            raise ImportError("PyYAML is required. Install with: pip install pyyaml")

        path = Path(path)
        with open(path) as f:
            data = yaml.safe_load(f)

        return cls.from_dict(data)

    @classmethod
    def from_json(cls, path: str | Path) -> ThinkRLConfig:
        """Load configuration from JSON file."""
        path = Path(path)
        with open(path) as f:
            data = json.load(f)

        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ThinkRLConfig:
        """Create config from dictionary."""
        # An empty or comment-only YAML/JSON parses to None; fail with a clear
        # message instead of an AttributeError deep inside the parser.
        if data is None:
            raise ValueError("Config is empty (parsed to None). Provide a non-empty YAML/JSON file.")

        # `data.get(k, {})` still returns None when the key is present but null
        # (e.g. `model:` with nothing under it), so coalesce each section to {}.
        # Parse nested configs
        model = ModelConfig(**(data.get("model") or {}))

        # Dynamic Algorithm Config Loading
        algo_data = data.get("algorithm") or {}
        # If algorithm is already an object, assume it's valid
        if not isinstance(algo_data, dict):
            algorithm = algo_data
        else:
            # Determine algorithm name
            algo_name = algo_data.get("name", "ppo")

            try:
                # Lazy import to avoid circular dependency
                from thinkrl.algorithms import get_config

                ConfigClass = get_config(algo_name)
                # Filter args that are valid for this config
                # (Optional: specialized configs might accept **kwargs, but we can be safe)
                # For now, we assume ConfigClass accepts relevant kwargs or we pass all
                # if it uses **kwargs (most do via dataclass or explicit init)
                # However, clean dataclasses don't take extra args by default unless __init__ is custom.
                # All ours are dataclasses.
                # Best practice: Filter keys against __annotations__
                valid_keys = ConfigClass.__annotations__.keys()
                # Also include fields if defined via dataclass field() (handled by annotations usually)

                # Check if the class allows extra args (unlikely for pure dataclass)
                # We will just pass what matches
                filtered_args = {k: v for k, v in algo_data.items() if k in valid_keys}

                # Special handling: some args might be passed that aren't in fields but handled by custom init?
                # Our configs are pure dataclasses generally.
                # Let's instantiate
                algorithm = ConfigClass(**filtered_args)

                # No algorithm config declares a `name` field, so the resolved name is lost
                # unless it is carried on the instance. Without it `cfg.algorithm.name`
                # raises AttributeError, and to_dict/from_dict silently round-trips every
                # algorithm back to the "ppo" default.
                algorithm.name = algo_name

            except Exception as e:
                logger.warning(f"Failed to load algorithm config for '{algo_name}': {e}. Falling back to dict.")
                algorithm = algo_data
        distributed = DistributedConfig(**(data.get("distributed") or {}))
        data_config = DataConfig(**(data.get("data") or {}))
        logging_config = LoggingConfig(**(data.get("logging") or {}))

        peft = None
        if "peft" in data and data["peft"]:
            peft = PeftConfig(**data["peft"])

        # Get top-level fields
        top_level = {
            k: v for k, v in data.items() if k not in ["model", "algorithm", "distributed", "data", "logging", "peft"]
        }

        return cls(
            model=model,
            algorithm=algorithm,
            distributed=distributed,
            data=data_config,
            logging=logging_config,
            peft=peft,
            **top_level,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert config to dictionary."""
        # Handle algorithm being either a dataclass or a plain dict
        if self.algorithm is None:
            algo_dict = None
        elif isinstance(self.algorithm, dict):
            algo_dict = self.algorithm
        else:
            # It's a dataclass, use asdict. `name` is carried on the instance rather than
            # declared as a field, so asdict drops it and it has to be put back.
            algo_dict = asdict(self.algorithm)
            name = getattr(self.algorithm, "name", None)
            if name is not None:
                algo_dict["name"] = name

        result = {
            "model": asdict(self.model),
            "algorithm": algo_dict,
            "distributed": asdict(self.distributed),
            "data": asdict(self.data),
            "logging": asdict(self.logging),
            "peft": asdict(self.peft) if self.peft else None,
            "max_steps": self.max_steps,
            "eval_steps": self.eval_steps,
            "save_steps": self.save_steps,
            "seed": self.seed,
        }
        return result

    def to_yaml(self, path: str | Path) -> None:
        """Save configuration to YAML file."""
        if not YAML_AVAILABLE:
            raise ImportError("PyYAML is required. Install with: pip install pyyaml")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    def to_json(self, path: str | Path) -> None:
        """Save configuration to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    def validate(self) -> list[str]:
        """
        Validate configuration consistency.

        Returns:
            List of validation errors (empty if valid)
        """
        errors = []

        # Check algorithm compatibility
        if self.algorithm is not None:
            # Handle both object and dict (fallback) configurations
            is_dict = isinstance(self.algorithm, dict)
            algo_name = self.algorithm.get("name", "ppo") if is_dict else getattr(self.algorithm, "name", "ppo")

            if algo_name in ["ppo", "vapo"] and self.peft:
                # Check value_coeff
                value_coeff = (
                    self.algorithm.get("value_coeff", 0.5) if is_dict else getattr(self.algorithm, "value_coeff", 0.5)
                )

                if self.peft.enabled and value_coeff > 0:
                    # Value model with LoRA needs special handling
                    pass

        # Check distributed settings
        if self.distributed.strategy.startswith("zero3"):
            if not self.distributed.offload_optimizer and not self.distributed.offload_param:
                logger.warning("ZeRO-3 without offloading may have high memory usage")

        # Check data settings
        if self.data.max_length < self.data.max_prompt_length + self.data.max_response_length:
            errors.append(
                f"max_length ({self.data.max_length}) should be >= "
                f"max_prompt_length + max_response_length "
                f"({self.data.max_prompt_length + self.data.max_response_length})"
            )

        for message in self.unhonoured_fields():
            logger.warning(message)

        return errors

    def unhonoured_fields(self) -> list[str]:
        """Report fields that are set to a non-default value and that nothing reads.

        These fields parse, type-check and then do nothing, which is worse than a missing
        field because the failure is invisible: `load_in_8bit: true` loads at full precision
        and reads as a model-size problem, `use_lora: true` runs a full fine-tune and reads
        as a too-small GPU. Until each one is wired, saying so is the honest behaviour.

        Entries are removed from UNHONOURED as the corresponding feature lands.
        """
        messages = []
        for section_name, field_name, reason in UNHONOURED:
            section = getattr(self, section_name, None)
            if section is None:
                continue
            current = getattr(section, field_name, None)
            default = getattr(type(section)(), field_name, None)
            if current != default:
                messages.append(
                    f"{section_name}.{field_name}={current!r} has no effect: {reason}"
                )
        return messages


def load_config(path: str | Path) -> ThinkRLConfig:
    """
    Load configuration from file.

    Supports YAML and JSON formats.

    Args:
        path: Path to config file

    Returns:
        ThinkRLConfig instance
    """
    path = Path(path)

    if path.suffix in [".yaml", ".yml"]:
        return ThinkRLConfig.from_yaml(path)
    elif path.suffix == ".json":
        return ThinkRLConfig.from_json(path)
    else:
        raise ValueError(f"Unsupported config format: {path.suffix}")


def save_config(config: ThinkRLConfig, path: str | Path) -> None:
    """
    Save configuration to file.

    Args:
        config: Configuration to save
        path: Output path (format determined by extension)
    """
    path = Path(path)

    if path.suffix in [".yaml", ".yml"]:
        config.to_yaml(path)
    elif path.suffix == ".json":
        config.to_json(path)
    else:
        raise ValueError(f"Unsupported config format: {path.suffix}")

    logger.info(f"Saved config to: {path}")


def merge_configs(base: ThinkRLConfig, overrides: dict[str, Any]) -> ThinkRLConfig:
    """
    Merge override values into base config.

    Args:
        base: Base configuration
        overrides: Dictionary of overrides (supports dot notation)

    Returns:
        New config with overrides applied

    Example:
        >>> config = merge_configs(base, {"algorithm.learning_rate": 1e-4})
    """
    base_dict = base.to_dict()

    for key, value in overrides.items():
        # Handle dot notation (e.g., "algorithm.learning_rate")
        parts = key.split(".")
        target = base_dict

        for part in parts[:-1]:
            if part not in target or target[part] is None:
                target[part] = {}
            target = target[part]

        target[parts[-1]] = value

    return ThinkRLConfig.from_dict(base_dict)


__all__ = [
    "ThinkRLConfig",
    "ModelConfig",
    "DistributedConfig",
    "DataConfig",
    "LoggingConfig",
    "PeftConfig",
    "load_config",
    "save_config",
    "merge_configs",
]
