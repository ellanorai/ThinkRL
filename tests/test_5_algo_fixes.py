"""CPU regression tests for PPO/VAPO tied-reward whitening, DPO grad accumulation, and the 5-algo runner."""

import copy
import csv
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from thinkrl.algorithms.base import BaseRLHFAlgorithm
from thinkrl.algorithms.dpo import DPOAlgorithm, DPOConfig
from thinkrl.algorithms.ppo import PPOAlgorithm, PPOConfig
from thinkrl.algorithms.vapo import VAPOAlgorithm, VAPOConfig
from thinkrl.training.dpo_trainer import DPOTrainer, DPOTrainerConfig


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 24, dim: int = 12):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab)
        self.vhead = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(self.vhead.weight)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        hidden = self.emb(input_ids)
        return {"logits": self.head(hidden), "values": self.vhead(hidden).squeeze(-1)}


class _TinyDPO(nn.Module):
    def __init__(self, vocab: int = 16, dim: int = 8):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, input_ids, attention_mask=None):
        return {"logits": self.head(self.emb(input_ids))}


def test_has_reward_variance():
    mask = torch.tensor([[False, True, True], [False, True, True]])
    assert not BaseRLHFAlgorithm.has_reward_variance(torch.tensor([0.0, 0.0]), mask)
    assert not BaseRLHFAlgorithm.has_reward_variance(torch.tensor([2.0, 2.0]), mask)
    assert not BaseRLHFAlgorithm.has_reward_variance(torch.tensor([1.0]), mask[:1])
    assert BaseRLHFAlgorithm.has_reward_variance(torch.tensor([0.0, 2.0]), mask)
    assert not BaseRLHFAlgorithm.has_reward_variance(torch.ones(2, 3), mask)
    assert BaseRLHFAlgorithm.has_reward_variance(torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]), mask)


@pytest.mark.parametrize("algo_cls,cfg_cls", [(PPOAlgorithm, PPOConfig), (VAPOAlgorithm, VAPOConfig)])
def test_tied_rewards_do_not_amplify_critic_noise_or_flip_sign(algo_cls, cfg_cls):
    torch.manual_seed(0)
    model = _TinyLM()
    algo = algo_cls(
        policy_model=model,
        config=cfg_cls(learning_rate=1e-4, gamma=1.0, n_epochs=1, batch_size=2, entropy_coeff=0.0, normalize_advantages=True),
    )
    inp = torch.randint(1, 20, (2, 6))
    msk = torch.ones_like(inp)
    lbl = inp.clone()
    lbl[:, :2] = -100

    # Prime the critic with one mixed rollout so V(s) is nonzero.
    algo.train_on_rollout({"input_ids": inp, "attention_mask": msk, "labels": lbl, "rewards": torch.tensor([2.0, 0.0])})

    inp2 = torch.randint(1, 20, (2, 6))
    lbl2 = inp2.clone()
    lbl2[:, :2] = -100
    m_zero = algo.train_on_rollout(
        {"input_ids": inp2, "attention_mask": msk, "labels": lbl2, "rewards": torch.tensor([0.0, 0.0])}
    )[0]
    assert abs(m_zero["mean_advantage"]) < 0.05
    assert m_zero["grad_norm"] < 0.1

    m_pos = algo.train_on_rollout(
        {"input_ids": inp2, "attention_mask": msk, "labels": lbl2, "rewards": torch.tensor([2.0, 2.0])}
    )[0]
    assert m_pos["mean_advantage"] > 0.1


def test_dpo_gradient_accumulation_and_trainer_flush():
    torch.manual_seed(0)
    policy = _TinyDPO()
    ref = copy.deepcopy(policy).requires_grad_(False).eval()
    opt = MagicMock(spec=torch.optim.Optimizer)
    algo = DPOAlgorithm(policy, ref, optimizer=opt, config=DPOConfig(gradient_accumulation_steps=2, clip_grad_norm=1.0))

    batch = {
        "chosen_input_ids": torch.randint(0, 16, (1, 5)),
        "chosen_attention_mask": torch.ones(1, 5, dtype=torch.long),
        "chosen_labels": torch.tensor([[-100, -100, 1, 2, 3]]),
        "rejected_input_ids": torch.randint(0, 16, (1, 5)),
        "rejected_attention_mask": torch.ones(1, 5, dtype=torch.long),
        "rejected_labels": torch.tensor([[-100, -100, 1, 2, 4]]),
    }
    assert algo.training_step(batch)["grad_norm"] == 0.0
    assert algo.update.pending == 1
    opt.step.assert_not_called()

    assert algo.training_step(batch)["grad_norm"] > 0.0
    assert algo.update.pending == 0
    opt.step.assert_called_once()

    # Trailing partial batch must be flushed by DPOTrainer.train().
    class _Tok:
        pad_token_id = 0
        eos_token_id = 1

    dataset = [
        {
            "prompt_length": 2,
            "chosen_input_ids": [2, 3, 4, 5, 1],
            "chosen_attention_mask": [1] * 5,
            "rejected_input_ids": [2, 3, 4, 6, 1],
            "rejected_attention_mask": [1] * 5,
        }
    ] * 3
    opt.reset_mock()
    trainer = DPOTrainer(
        algorithm=algo,
        tokenizer=_Tok(),
        train_dataset=dataset,
        args=DPOTrainerConfig(per_device_train_batch_size=1),
        device="cpu",
    )
    trainer.train()
    assert opt.step.call_count == 2
    assert algo.update.pending == 0


def test_5_algo_runner_helpers_and_collapse_detection(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/colab"))
    import gsm8k_trainers as gt
    import run_5_algos_overnight as r5

    # select_best_pair prefers highest reward correct and closest-length wrong.
    cands = [
        {"token_ids": [1] * 50, "reward": 1.0, "ended_eos": True},
        {"token_ids": [2] * 40, "reward": 2.0, "ended_eos": True},
        {"token_ids": [3] * 10, "reward": 0.0, "ended_eos": True},
        {"token_ids": [4] * 42, "reward": 0.0, "ended_eos": True},
    ]
    chosen, rejected = r5.select_best_pair(cands)
    assert chosen["reward"] == 2.0
    assert rejected["token_ids"] == [4] * 42

    # load_pairs_jsonl round-trip.
    pairs_file = tmp_path / "pairs.jsonl"
    pairs_file.write_text(
        json.dumps(
            {
                "prompt_length": 2,
                "chosen_input_ids": [1, 2, 3, 4],
                "chosen_attention_mask": [1, 1, 1, 1],
                "rejected_input_ids": [1, 2, 5, 4],
                "rejected_attention_mask": [1, 1, 1, 1],
            }
        )
        + "\n",
        encoding="utf8",
    )
    loaded = gt.load_pairs_jsonl(pairs_file)
    assert len(loaded) == 1 and loaded[0]["prompt_length"] == 2

    # Check calibrated flags per algorithm.
    dpo_opts = r5.options_for_method(
        "dpo", r5.OVERNIGHT, seed=42, base_cache=tmp_path, pairs_jsonl=pairs_file, model="m", model_revision="rev"
    )
    assert dpo_opts[dpo_opts.index("--lr") + 1] == "1e-6"
    assert "--pairs-jsonl" in dpo_opts and dpo_opts[dpo_opts.index("--grad-accum") + 1] == "4"
    ipo_opts = r5.options_for_method(
        "ipo", r5.OVERNIGHT, seed=42, base_cache=tmp_path, pairs_jsonl=pairs_file, model="m", model_revision="rev"
    )
    assert "--ipo-length-norm" in ipo_opts and ipo_opts[ipo_opts.index("--ipo-tau") + 1] == "5.0"
    copo_opts = r5.options_for_method(
        "copo", r5.OVERNIGHT, seed=42, base_cache=tmp_path, pairs_jsonl=pairs_file, model="m", model_revision="rev"
    )
    assert "--copo-no-original-pairs" in copo_opts and "--encoder-fp16" in copo_opts
    assert copo_opts[copo_opts.index("--copo-update-ref-every") + 1] == "16"
    ppo_opts = r5.options_for_method(
        "ppo", r5.OVERNIGHT, seed=42, base_cache=tmp_path, pairs_jsonl=pairs_file, model="m", model_revision="rev"
    )
    assert ppo_opts[ppo_opts.index("--rollout-batch-size") + 1] == "2"
    assert ppo_opts[ppo_opts.index("--ppo-mini-batch") + 1] == "2"

    # write_comparison flags collapsed outputs cleanly.
    seed_dir = tmp_path / "seed-42" / "jobs"
    good_ans = "To solve this problem step by step, we carefully read every number, compute the intermediate totals cleanly, and verify the arithmetic before concluding.\n#### 1"
    for name, delta_ans, ans_text in [("dpo", 1, "#### 42 (for example: 42)"), ("ipo", 6, good_ans)]:
        job_dir = seed_dir / name
        job_dir.mkdir(parents=True)
        res = {
            "algorithm": name,
            "rows": {"test": list(range(10))},
            "base": {"correct": 4, "total": 10, "correct_rows": [0, 1, 2, 3]},
            "base_strict": {"correct": 1, "total": 10, "correct_rows": [0]},
            name: {"correct": delta_ans, "total": 10, "correct_rows": list(range(delta_ans)), "avg_chars": len(ans_text), "eval_seconds": 1.0},
            "trained_strict": {"correct": 1, "total": 10, "correct_rows": [0]},
            "training": {"steps": 4, "weights_changed": True, "peak_allocated_mib": 100, "train_seconds": 2.0},
            "hyperparams": {"learning_rate": 1e-6, "reward_rule": "on_policy_pairs"},
        }
        (job_dir / "results.json").write_text(json.dumps(res), encoding="utf8")
        (job_dir / f"{name}_answers.jsonl").write_text(
            "\n".join(json.dumps({"row": i, "answer": ans_text, "target": "1", "tokens": 10}) for i in range(10)) + "\n",
            encoding="utf8",
        )
    has_issues = r5.write_comparison(tmp_path, [42], ("dpo", "ipo"))
    assert has_issues is True
    rows = {r["algorithm"]: r for r in csv.DictReader((tmp_path / "comparison.csv").read_text(encoding="utf8").splitlines())}
    assert rows["dpo"]["status"] == "COLLAPSED"
    assert rows["ipo"]["status"] == "ok"
    assert float(rows["dpo"]["pct_start_hash"]) == 100.0
    assert float(rows["dpo"]["pct_for_example_42"]) == 100.0
    assert float(rows["ipo"]["bonferroni_p"]) == pytest.approx(min(1.0, float(rows["ipo"]["paired_p"]) * 2), abs=1e-5)
