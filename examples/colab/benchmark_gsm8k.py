"""Direct-answer GSM8K pilot with lm-eval generation and binary final-answer rewards."""

import argparse
from decimal import Decimal
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import unicodedata


MODEL = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DATA = "740312add88f781978c0658806c59bc2815b9866"
LIMIT = 10
GROUP = 4
SEED = 42


def key(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def grade(response, target):
    line = response.partition("\n")[0].strip()
    if not re.fullmatch(r"\$?[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\.?", line):
        return 0
    return int(Decimal(line.removeprefix("$").removesuffix(".").replace(",", "")) == Decimal(target))


def gold(row):
    _, sep, answer = row["answer"].rpartition("####")
    if not sep:
        raise ValueError("Missing GSM8K answer")
    return str(Decimal(answer.strip().replace(",", "")))


def select(train, test, count, size):
    held = {key(row["question"]) for row in test}
    pool = {}
    for i, row in enumerate(train):
        pool.setdefault(key(row["question"]), i)
    eligible = [i for q, i in pool.items() if q not in held]
    eligible.sort(key=lambda i: len(train[i]["question"]))
    rng = random.Random(SEED)
    return dict(
        demos=eligible[:2],
        train=rng.sample(eligible[2:], count),
        test=rng.sample(range(len(test)), size),
        excluded_keys=len(held.intersection(pool)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--train-size", type=int, default=128)
    parser.add_argument("--eval-size", type=int, default=100)
    args = parser.parse_args()
    if min(args.train_size, args.eval_size) < 1:
        parser.error("Use positive sample counts")
    from huggingface_hub import hf_hub_download
    from lm_eval.api.instance import Instance
    from lm_eval.models.huggingface import HFLM
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

    from thinkrl.training.dr_grpo_trainer import DrGRPOConfig, DrGRPOTrainer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.require_cuda and device != "cuda":
        raise RuntimeError("Select a GPU runtime")
    set_seed(SEED)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)

    def read(split):
        return pq.read_table(
            hf_hub_download("openai/gsm8k", f"main/{split}-00000-of-00001.parquet", repo_type="dataset", revision=DATA)
        ).to_pylist()

    train, test = read("train"), read("test")
    rows = select(train, test, args.train_size, args.eval_size)
    prefix = "".join(f"Question: {train[i]['question']}\nAnswer: {gold(train[i])}\n\n" for i in rows["demos"])

    def prompt(row):
        return prefix + "Question: " + row["question"] + "\nAnswer:"

    prompts = [prompt(test[i]) for i in rows["test"]]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, torch_dtype=torch.float32).to(device)

    def evaluate(policy):
        backend = HFLM(pretrained=policy.eval(), tokenizer=tok, batch_size=4, device=device)
        requests = [
            Instance(
                request_type="generate_until",
                doc={},
                arguments=(p, dict(until=["\n"], max_gen_toks=LIMIT, do_sample=False, temperature=0.0)),
                idx=i,
                metadata=("gsm8k_direct", i, 1),
            )
            for i, p in enumerate(prompts)
        ]
        answers = backend.generate_until(requests)
        hits = [i for i, a in zip(rows["test"], answers, strict=True) if grade(a, gold(test[i]))]
        return dict(correct=len(hits), total=len(prompts), accuracy=len(hits) / len(prompts), correct_rows=hits)

    def save(name):
        (out / name).write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")

    report = dict(
        model=MODEL,
        model_revision=REV,
        data_revision=DATA,
        seed=SEED,
        rows=rows,
        code=os.getenv("THINKRL_REVISION"),
        device=torch.cuda.get_device_name() if device == "cuda" else device,
        protocol="lm-eval HFLM, two train examples, greedy numeric first line",
        max_tokens=LIMIT,
        prompt_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
    )
    report["base"] = evaluate(model)
    save("base.json")
    print("Base", report["base"], flush=True)
    dataset = []
    for i in rows["train"]:
        p = prompt(train[i])
        ids = torch.tensor(tok.encode(p, add_special_tokens=False))
        dataset.append(dict(input_ids=ids, attention_mask=torch.ones_like(ids), prompt_text=p, target=gold(train[i])))
    stats = dict(hits=0, samples=0, mixed_groups=0, group_size=GROUP, learning_rate=1e-6)

    def reward(prompts, completions, targets):
        scores = [grade(a, t) for a, t in zip(completions, targets, strict=True)]
        stats["hits"] += sum(scores)
        stats["samples"] += len(scores)
        stats["mixed_groups"] += int(min(scores) != max(scores))
        return torch.tensor(scores, dtype=torch.float32)

    set_seed(SEED)
    before = next(model.parameters()).detach().cpu().clone()
    trainer = DrGRPOTrainer(
        model=model,
        tokenizer=tok,
        dataset=dataset,
        reward_fn=reward,
        device=device,
        config=DrGRPOConfig(group_size=GROUP, kl_coeff=0, entropy_coeff=0, n_epochs=1),
        optimizer=torch.optim.AdamW(model.parameters(), lr=stats["learning_rate"], weight_decay=0, foreach=False),
        generation_config=GenerationConfig(
            max_new_tokens=LIMIT, num_return_sequences=GROUP, temperature=1.0, top_k=0, top_p=1.0, do_sample=True
        ),
    )
    trainer.train(steps=len(dataset), batch_size=1)
    stats["embedding_changed"] = not torch.equal(before, next(model.parameters()).detach().cpu())
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Non-finite checkpoint")
    print("Training", stats, flush=True)
    report["training"] = stats
    checkpoint = out / "checkpoint"
    model.save_pretrained(checkpoint)
    tok.save_pretrained(checkpoint)
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    report["dr_grpo"] = evaluate(AutoModelForCausalLM.from_pretrained(checkpoint).to(device))
    if device == "cuda":
        report["peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    print("Dr.GRPO", report["dr_grpo"])
    save("results.json")


if __name__ == "__main__":
    main()
