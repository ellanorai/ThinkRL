"""Run the Colab trainers with controlled feedback on Qwen 0.5B. Requires CUDA."""

import argparse
import copy
import gc
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gsm8k_trainers import METHODS, PAIRED, fit
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

from peft import LoraConfig, get_peft_model
from thinkrl.algorithms.copo import COPOAlgorithm


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def check(name, base, tokenizer, group_size=4):
    set_seed(42)
    tok = copy.deepcopy(tokenizer)
    tok.padding_side = "left"
    tok.model_input_names = ["input_ids", "attention_mask"]
    model = get_peft_model(
        copy.deepcopy(base).cuda(),
        LoraConfig(
            r=16,
            lora_alpha=32,
            task_type="CAUSAL_LM",
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-5, weight_decay=0, foreach=False)
    prompt = "What is 3 plus 3? Answer:"
    ids = torch.tensor(tok.encode(prompt, add_special_tokens=False))
    row = dict(input_ids=ids, attention_mask=torch.ones_like(ids), prompt_text=prompt, target="6")
    n = 4
    calls = 0
    gradients = []
    updates = []
    before = [p.detach().clone() for p in params]

    def feedback(prompts, completions, targets=None):
        nonlocal calls
        calls += 1
        if name == "star":
            # First question and its hinted retry fail, following answers pass.
            return torch.tensor([float(calls > 2)])
        if calls == 2:
            return torch.zeros(len(prompts))
        if calls == 3:
            return torch.ones(len(prompts))
        return torch.arange(len(prompts)).float() % 2

    def score(self, prompts, responses):
        return [feedback(group, group).tolist() for group in responses]

    def observe(opt, args, kwargs):
        grad = torch.stack([p.grad.detach().abs().max() for p in params if p.grad is not None]).max()
        assert torch.isfinite(grad)
        gradients.append(grad.item())
        updates.append(calls)

    optimizer.register_step_pre_hook(observe)
    config = SimpleNamespace(
        algorithm=name,
        model=MODEL,
        model_revision=REVISION,
        seed=42,
        lr=2e-5,
        group_size=group_size,
        max_new_tokens=4,
        inspect_every=0,
        controlled_rewards=True,
    )
    generation = GenerationConfig(
        max_new_tokens=4,
        num_return_sequences=group_size,
        repetition_penalty=1.0,
        do_sample=True,
        top_k=0,
        top_p=1.0,
        temperature=1.0,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    with patch.object(COPOAlgorithm, "score_responses", score):
        fit(config, model, tok, [row] * n, ["3 + 3 = 6. #### 6"] * n, feedback, optimizer, generation)
    delta = torch.stack([(p.detach() - old).abs().max() for p, old in zip(params, before, strict=True)]).max()
    assert torch.isfinite(delta) and delta.item() > 0
    assert all(value > 0 for value in gradients), "Optimizer stepped with zero policy gradient"
    if name in ("dr_grpo", "gspo", "dapo", "copo"):
        assert updates == [1, 4], updates
    if name == "reinforce":
        assert updates == [1, 3, 4], updates
    if name not in PAIRED - {"copo"} and name != "star":
        assert calls == 4 and 4 in updates
    return dict(
        calls=calls,
        updates=updates,
        gradient_max=gradients,
        weight_delta=delta.item(),
        peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-size", type=int, choices=(2, 4), default=4)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float16)
    report = dict(
        model=MODEL, revision=REVISION, gpu=torch.cuda.get_device_name(), group_size=args.group_size, results={}
    )
    for name in args.methods:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        print("CHECK", name, flush=True)
        try:
            result = check(name, base, tok, args.group_size)
        except Exception as error:
            import traceback

            traceback.print_exc()
            result = {"error": repr(error)}
        print("RESULT", name, result, flush=True)
        report["results"][name] = result
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    if any("error" in row for row in report["results"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
