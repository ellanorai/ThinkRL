"""Audit the frozen GSM8K ranker using CPU features and train-only pairs."""

import os


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import json
from pathlib import Path

from benchmark_gsm8k_lora import DATA_REVISION, format_prompt, gold_answer, select_rows
from gsm8k_trainers import gsm8k_scorer, preference_pairs
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from run_4060 import REVISION
import torch
from transformers import AutoModel, AutoTokenizer, DynamicCache

from thinkrl.models.loss import PairWiseLoss
from thinkrl.models.reward_model import RewardModel


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@torch.no_grad()
def features(model, pair):
    """Share only the identical prefix. Feed both final numbers and EOS independently."""
    a, b = (pair[k + "_input_ids"] for k in ("chosen", "rejected"))
    n = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    cache = DynamicCache()
    model(torch.tensor([a[:n]]), past_key_values=cache, use_cache=True)
    cache.batch_repeat_interleave(2)
    tails = [torch.tensor(row[n:]) for row in (a, b)]
    ids = torch.nn.utils.rnn.pad_sequence(tails, batch_first=True)
    outputs = model(ids, past_key_values=cache, use_cache=True)
    return outputs.last_hidden_state[torch.arange(2), [len(t) - 1 for t in tails]].clone()


def probe(matrix, seed, train_size=96):
    torch.manual_seed(seed)
    head = torch.nn.Linear(matrix.shape[-1], 1, bias=False)
    torch.nn.init.normal_(head.weight, std=0.02)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-5, weight_decay=0)
    criterion = PairWiseLoss()

    @torch.no_grad()
    def wins(data):
        scores = head(data).squeeze(-1)
        return int((scores[:, 0] > scores[:, 1]).sum())

    hold = matrix[train_size:]
    initial = wins(hold)
    for i in torch.randperm(train_size):
        opt.zero_grad()
        scores = head(matrix[i]).flatten()
        loss, _ = criterion(scores[:1], scores[1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return dict(
        seed=seed, before=initial, train=wins(matrix[:train_size]), held=wins(hold), reversed=wins(hold.flip(1))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--verify-only", action="store_true", help="Check both scoring rules without loading the encoder"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(5, torch.get_num_threads()))
    path = hf_hub_download(
        "openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset", revision=DATA_REVISION
    )
    train = pq.read_table(path).to_pylist()
    indices = select_rows(train, [], 128, 0, 42)["train"]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    dataset = [
        dict(
            input_ids=torch.tensor(tok.encode(format_prompt(tok, train[i]["question"]), add_special_tokens=False)),
            target=gold_answer(train[i]),
            prompt_text=format_prompt(tok, train[i]["question"]),
        )
        for i in indices
    ]
    pairs = preference_pairs(dataset, [train[i]["answer"] for i in indices], tok, 42)
    checks = {}
    # Supply training targets only at scoring time. No held pair trains a head.
    for strict in (False, True):
        scorer = gsm8k_scorer(dataset[96:], tok.eos_token, strict)
        correct = 0
        for row, pair in zip(dataset[96:], pairs[96:], strict=True):
            answers = [
                tok.decode(pair[side + "_input_ids"][pair["prompt_length"] :]) for side in ("chosen", "rejected")
            ]
            ordered = [scorer(row["prompt_text"], text) for text in answers]
            reversed_scores = [scorer(row["prompt_text"], text) for text in reversed(answers)]
            correct += int(ordered == [1, 0] and reversed_scores == [0, 1])
        checks["strict" if strict else "legacy"] = correct
    print("Correct in both orders out of 32", checks)
    (args.output / "verifier.json").write_text(json.dumps(checks) + "\n", encoding="utf8")
    if checks != {"legacy": 32, "strict": 32}:
        raise ValueError("Wrong ranking on synthetic pairs")
    if args.verify_only:
        return
    encoder = (
        AutoModel.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float32).eval().requires_grad_(False)
    )
    if next(encoder.parameters()).device.type != "cpu":
        raise RuntimeError("CPU only")
    reward = RewardModel(encoder).eval()
    rows = []
    for i, pair in enumerate(pairs):
        values = features(encoder, pair)
        if i == 0:
            with torch.no_grad():
                for j, key in enumerate(("chosen", "rejected")):
                    ids = torch.tensor([pair[key + "_input_ids"]])
                    expected = reward(ids, attention_mask=torch.ones_like(ids))
                    torch.testing.assert_close(reward.reward_head(values[j]), expected, rtol=0.001, atol=0.001)
        rows.append(values)
        if (i + 1) % 8 == 0 or i == 0:
            print(i + 1, "of", len(pairs), flush=True)
    matrix = torch.stack(rows)
    result = dict(
        model=MODEL,
        revision=REVISION,
        train_ids=indices[:96],
        held_ids=indices[96:],
        scores=[probe(matrix, s) for s in range(42, 52)],
    )
    print(result["scores"])
    (args.output / "ranker.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
