"""Regression tests for precision/AMP wiring, GRPO cleanup, and REINFORCE++ parity."""

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from typer.testing import CliRunner

from thinkrl.algorithms.grpo import GRPOAlgorithm, GRPOConfig
from thinkrl.algorithms.reinforce_pp import REINFORCEPPAlgorithm, REINFORCEPPConfig
from thinkrl.cli.main import app
from thinkrl.cli.options import SYSTEM_PROMPT_PRESETS


runner = CliRunner()

GRPO = ["grpo", "--model", "gpt2", "--ref-model", "gpt2", "--dataset", "fake_dataset"]
RPP = ["reinforce-pp", "--model", "gpt2", "--ref-model", "gpt2", "--dataset", "fake_dataset"]


@pytest.fixture(autouse=True)
def mock_distributed():
    with patch("thinkrl.utils.distributed_util.init_distributed"), patch(
        "thinkrl.utils.distributed_util.get_local_rank", return_value=0
    ):
        yield


@pytest.fixture
def mock_get_model():
    with patch("thinkrl.models.loader.get_model") as mock:
        yield mock


@pytest.fixture
def mock_dataset():
    with patch("thinkrl.data.datasets.RLHFDataset") as mock:
        mock.return_value.__len__.return_value = 100
        yield mock


@pytest.fixture
def mock_tokenizer():
    with patch("transformers.AutoTokenizer") as mock:
        mock.from_pretrained.return_value.pad_token = "<eos>"
        mock.from_pretrained.return_value.pad_token_id = 0
        mock.from_pretrained.return_value.eos_token_id = 1
        yield mock


@pytest.fixture
def grpo_trainer():
    with patch("thinkrl.training.grpo_trainer.GRPOTrainer") as mock:
        yield mock


@pytest.fixture
def rpp_trainer():
    with patch("thinkrl.training.reinforce_pp_trainer.ReinforcePPTrainer") as mock:
        yield mock


# --- Precision resolution & model loading ---------------------------------------------


@pytest.mark.parametrize(
    ("flags", "expected_mode", "expected_bf16", "expected_fp16"),
    [
        (["--precision", "fp32"], "fp32", False, False),
        (["--precision", "bf16"], "bf16", True, False),
        (["--precision", "fp16"], "fp16", False, True),
        (["--no-bf16"], "fp32", False, False),
        (["--fp16"], "fp16", False, True),
    ],
)
def test_grpo_precision_flags_and_legacy_aliases(
    flags, expected_mode, expected_bf16, expected_fp16, grpo_trainer, mock_get_model, mock_dataset, mock_tokenizer, reward_args, tmp_path
):
    result = runner.invoke(app, [*GRPO, *reward_args, "--output-dir", str(tmp_path / "out"), *flags])

    assert result.exit_code == 0, result.output
    for _, kwargs in mock_get_model.call_args_list:
        assert kwargs["bf16"] is expected_bf16
        assert kwargs["fp16"] is expected_fp16
    assert grpo_trainer.call_args.kwargs["precision"] == expected_mode


def test_precision_rejects_invalid_value_and_conflicts(mock_get_model, reward_args):
    bad = runner.invoke(app, [*GRPO, *reward_args, "--precision", "fp8"])
    assert bad.exit_code == 1
    assert "--precision" in bad.output
    mock_get_model.assert_not_called()

    conflict = runner.invoke(app, [*GRPO, *reward_args, "--precision", "fp32", "--bf16"])
    assert conflict.exit_code == 1
    assert "not both" in conflict.output
    mock_get_model.assert_not_called()


def test_actor_explicitly_sets_float32_when_bf16_and_fp16_are_false():
    from thinkrl.models.actor import Actor

    with patch("thinkrl.models.actor.AutoConfig") as mock_cfg, patch(
        "thinkrl.models.actor.AutoModelForCausalLM"
    ) as mock_lm:
        mock_cfg.from_pretrained.return_value = MagicMock(use_cache=True)
        Actor("fake/model", bf16=False, fp16=False, use_flash_attention=False)

    assert mock_lm.from_pretrained.call_args.kwargs["torch_dtype"] is torch.float32


def test_loader_keeps_fp32_master_weights_for_full_param_fp16_actor_but_fp16_for_ref_and_lora():
    from thinkrl.models.loader import _load_from_hf

    with patch("thinkrl.models.actor.Actor") as mock_actor:
        _load_from_hf("m", "actor", bf16=False, fp16=True, lora_rank=0)
        assert mock_actor.call_args.kwargs["fp16"] is False

        _load_from_hf("m", "actor", bf16=False, fp16=True, lora_rank=8)
        assert mock_actor.call_args.kwargs["fp16"] is True

        _load_from_hf("m", "ref", bf16=False, fp16=True, lora_rank=0)
        assert mock_actor.call_args.kwargs["fp16"] is True


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 16, dim: int = 8):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.proj = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        return {"logits": self.head(torch.relu(self.proj(self.emb(input_ids))))}


@pytest.mark.parametrize("precision", ["fp32", "bf16", "fp16"])
def test_grpo_and_reinforce_pp_step_with_amp(precision):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        pytest.skip("GPU does not support bf16")

    def _make_batch():
        input_ids = torch.randint(0, 16, (4, 6), device=device)
        attention_mask = torch.ones_like(input_ids)
        labels = input_ids.clone()
        labels[:, :2] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "rewards": torch.tensor([1.0, 0.0, 1.0, 0.0], device=device),
        }

    # GRPO with FP32 master weights + AMP
    grpo = GRPOAlgorithm(
        policy_model=_TinyCausalLM().to(device),
        ref_model=_TinyCausalLM().to(device),
        config=GRPOConfig(group_size=2, beta=0.04),
        precision=precision,
    )
    grpo.to(device)
    metrics = grpo.training_step(_make_batch())
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert all(torch.isfinite(p).all() for p in grpo.policy_model.parameters())

    # REINFORCE++ with FP32 master weights + AMP
    rpp = REINFORCEPPAlgorithm(
        policy_model=_TinyCausalLM().to(device),
        ref_model=_TinyCausalLM().to(device),
        config=REINFORCEPPConfig(group_size=2, mode="baseline"),
        precision=precision,
    )
    rpp.to(device)
    batch = _make_batch()
    batch["old_log_probs"] = torch.zeros(4, 6, device=device)
    rpp_metrics = rpp.training_step(batch)
    assert torch.isfinite(torch.tensor(rpp_metrics["loss"]))
    assert all(torch.isfinite(p).all() for p in rpp.policy_model.parameters())


def test_reinforce_pp_grad_accum_preserves_gradients_until_step():
    policy = _TinyCausalLM()
    ref = _TinyCausalLM()
    rpp = REINFORCEPPAlgorithm(
        policy_model=policy,
        ref_model=ref,
        config=REINFORCEPPConfig(group_size=2, mode="baseline", gradient_accumulation_steps=2),
    )
    input_ids = torch.randint(0, 16, (4, 6))
    labels = input_ids.clone()
    labels[:, :2] = -100
    batch = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
        "rewards": torch.tensor([1.0, 0.0, 1.0, 0.0]),
        "old_log_probs": torch.zeros(4, 6),
    }
    before = [p.detach().clone() for p in policy.parameters()]
    rpp.training_step(batch, accumulate_grad=True)
    # Gradients accumulated, weights untouched
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, policy.parameters()))

    m2 = rpp.training_step(batch, accumulate_grad=False)
    assert "grad_norm" in m2 and m2["grad_norm"] > 0


# --- GRPO fixes -----------------------------------------------------------------------


def test_grpo_allows_no_ref_model_when_kl_coeff_is_zero(
    grpo_trainer, mock_get_model, mock_dataset, mock_tokenizer, reward_args, tmp_path
):
    result = runner.invoke(
        app,
        ["grpo", "--model", "gpt2", "--dataset", "fake_dataset", *reward_args, "--kl-coeff", "0", "--output-dir", str(tmp_path / "out")],
    )

    assert result.exit_code == 0, result.output
    model_types = [kw["model_type"] for _, kw in mock_get_model.call_args_list]
    assert model_types == ["actor"]
    assert grpo_trainer.call_args.kwargs["ref_model"] is None


def test_grpo_help_hides_dead_flags_and_shows_unified_precision():
    result = runner.invoke(app, ["grpo", "--help"], env={"COLUMNS": "300", "TERMINAL_WIDTH": "300"})

    assert result.exit_code == 0
    assert "--precision" in result.output.lower()  # help shows --Precision; any case is accepted
    assert "--grad-accum" not in result.output.lower()
    assert "--deepspeed" not in result.output.lower()
    assert "--bf16" not in result.output.lower()
    assert "--fp16" not in result.output.lower()


def test_grpo_essential_knobs_and_fail_fast_reward(
    grpo_trainer, mock_get_model, mock_dataset, mock_tokenizer, reward_args, tmp_path
):
    bad = runner.invoke(app, [*GRPO, "--reward-fn", f"{tmp_path / 'nope.py'}:fn"])
    assert bad.exit_code == 1
    mock_get_model.assert_not_called()

    ok = runner.invoke(
        app,
        [
            *GRPO,
            *reward_args,
            "--output-dir",
            str(tmp_path / "out"),
            "--clip-epsilon",
            "0.15",
            "--max-steps",
            "12",
            "--lora-r",
            "8",
            "--lora-alpha",
            "32",
            "--load-in-4bit",
        ],
    )
    assert ok.exit_code == 0, ok.output
    assert grpo_trainer.call_args.kwargs["config"].clip_epsilon == 0.15
    assert grpo_trainer.return_value.train.call_args.kwargs["steps"] == 12
    (actor_kw,) = [kw for _, kw in mock_get_model.call_args_list if kw["model_type"] == "actor"]
    assert actor_kw["lora_alpha"] == 32
    assert actor_kw["load_in_4bit"] is True


# --- REINFORCE++ parity fixes ---------------------------------------------------------


def test_reinforce_pp_parity_options_and_decoupled_epochs(
    rpp_trainer, mock_get_model, mock_dataset, mock_tokenizer, reward_args, tmp_path
):
    with patch("thinkrl.logging.tensorboard.TensorBoardLogger") as tb:
        result = runner.invoke(
            app,
            [
                *RPP,
                *reward_args,
                "--output-dir",
                str(tmp_path / "out"),
                "--epochs",
                "3",
                "--updates-per-rollout",
                "2",
                "--kl-coeff",
                "0.05",
                "--clip-epsilon",
                "0.15",
                "--max-new-tokens",
                "384",
                "--system-prompt",
                "math",
                "--vllm-url",
                "http://10.0.0.2:9000",
                "--vllm-sync-world-size",
                "4",
                "--save-every",
                "10",
                "--eval-split",
                "test",
                "--eval-every",
                "20",
                "--inspect-every",
                "5",
                "--precision",
                "fp32",
            ],
        )

    assert result.exit_code == 0, result.output
    cfg = rpp_trainer.call_args.kwargs["config"]
    assert cfg.n_epochs == 2
    assert cfg.beta == 0.05 and cfg.kl_loss_coeff == 0.05
    assert cfg.clip_epsilon == 0.15
    gen = rpp_trainer.call_args.kwargs["generation_config"]
    assert gen.max_new_tokens == 384
    assert rpp_trainer.call_args.kwargs["vllm_url"] == "http://10.0.0.2:9000"
    assert rpp_trainer.call_args.kwargs["vllm_sync_world_size"] == 4
    assert rpp_trainer.call_args.kwargs["precision"] == "fp32"
    assert "output_dir" not in rpp_trainer.call_args.kwargs

    train_kw = rpp_trainer.return_value.train.call_args.kwargs
    assert train_kw["steps"] == 3 * (100 // 4)
    assert train_kw["save_every"] == 10
    assert train_kw["eval_every"] == 20
    assert train_kw["inspect_every"] == 5
    assert train_kw["metric_logger"] is tb.return_value
    tb.return_value.finish.assert_called_once()
    assert mock_dataset.call_args_list[0].kwargs["system_prompt"] == SYSTEM_PROMPT_PRESETS["math"]


def test_reinforce_pp_validates_mode_and_logging_backend(mock_get_model, reward_args):
    bad_mode = runner.invoke(app, [*RPP, *reward_args, "--mode", "invalid"])
    assert bad_mode.exit_code == 1
    assert "--mode" in bad_mode.output
    mock_get_model.assert_not_called()

    bad_log = runner.invoke(app, [*RPP, *reward_args, "--logging-backend", "mlflow"])
    assert bad_log.exit_code == 1
    assert "--logging-backend" in bad_log.output
    mock_get_model.assert_not_called()


# --- Sibling CLIs epochs/updates-per-rollout alignment --------------------------------


@pytest.mark.parametrize(
    ("cmd", "trainer_path", "default_updates"),
    [
        ("ppo", "thinkrl.training.ppo_trainer.PPOTrainer", 4),
        ("vapo", "thinkrl.training.vapo_trainer.VAPOTrainer", 2),
        ("dapo", "thinkrl.training.dapo_trainer.DAPOTrainer", 1),
        ("dr-grpo", "thinkrl.training.dr_grpo_trainer.DrGRPOTrainer", 1),
        ("prime", "thinkrl.training.prime_trainer.PRIMETrainer", 1),
    ],
)
def test_sibling_rl_clis_decouple_epochs_and_forward_precision(
    cmd, trainer_path, default_updates, mock_get_model, mock_dataset, mock_tokenizer, reward_args, tmp_path
):
    with patch(trainer_path) as trainer:
        result = runner.invoke(
            app,
            [cmd, "--model", "gpt2", "--dataset", "fake_dataset", *reward_args, "--output-dir", str(tmp_path / "out"), "--epochs", "2", "--precision", "fp32"],
        )

    assert result.exit_code == 0, result.output
    assert trainer.call_args.kwargs["config"].n_epochs == default_updates
    assert trainer.call_args.kwargs["precision"] == "fp32"
