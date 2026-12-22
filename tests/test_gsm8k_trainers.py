"""Offline LoRA wiring tests. No downloads or task accuracy claims."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
import torch
from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from peft import LoraConfig, get_peft_model


@pytest.mark.parametrize(
    "name", "grpo dr_grpo star ppo vapo dapo gspo papo prime kto reinforce_pp reinforce rloo ipo orpo dpo copo".split()
)
def test_lora(name, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/colab"))
    from gsm8k_trainers import fit
    from transformers import AutoModel

    load_backbone = AutoModel.from_pretrained

    def pinned(*args, **kwargs):
        assert kwargs["revision"] == "rev_stub"
        return load_backbone(*args, **kwargs)

    monkeypatch.setattr(AutoModel, "from_pretrained", pinned)
    torch.manual_seed(42)
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
    )
    base = LlamaForCausalLM(cfg)
    base.generation_config.repetition_penalty = 1.1
    base.save_pretrained(tmp_path)
    penalties = []
    prepare = base._prepare_generation_config

    def record_generation(*args, **kwargs):
        config, rest = prepare(*args, **kwargs)
        penalties.append(config.repetition_penalty)
        return config, rest

    monkeypatch.setattr(base, "_prepare_generation_config", record_generation)
    net = get_peft_model(
        base.half().cuda() if torch.cuda.is_available() else base,
        LoraConfig(r=4, lora_alpha=8, task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]),
    )
    backend = Tokenizer(models.WordLevel({str(i): i for i in range(32)}, unk_token="2"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="0", eos_token="1", model_max_length=128, padding_side="left"
    )
    tok.model_input_names = ["input_ids", "attention_mask"]
    data = [
        dict(
            input_ids=torch.tensor([3, 4]),
            attention_mask=torch.ones(2, dtype=torch.long),
            prompt_text="3 4",
            target="6",
        )
        for _ in range(2)
    ]

    # Exercise the single-prompt DAPO path with a fully filtered middle group.
    if name == "dapo":
        data.append(data[0].copy())
    group_size = 4 if name == "dapo" else 2
    calls = 0

    def reward(prompts, completions, targets):
        nonlocal calls
        calls += 1
        if name == "dapo" and calls == 2:
            return torch.zeros(len(prompts))
        assert targets == ["6"] * len(prompts)
        return (1 - torch.arange(len(prompts)) % 2).float()

    params = [p for p in net.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in params]
    args = SimpleNamespace(
        algorithm=name,
        model=str(tmp_path),
        model_revision="rev_stub",
        seed=42,
        lr=0.001,
        group_size=group_size,
        max_new_tokens=4,
        inspect_every=0,
    )
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)
    updates = []
    optimizer.register_step_post_hook(lambda *_: updates.append(calls))
    fit(
        args,
        net,
        tok,
        data,
        ["5 #### 6"] * len(data),
        reward,
        optimizer,
        GenerationConfig(
            max_new_tokens=4,
            num_return_sequences=group_size,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            do_sample=True,
            pad_token_id=0,
            eos_token_id=1,
        ),
    )
    if name not in {"dpo", "ipo", "orpo", "copo"}:
        assert penalties and set(penalties) == {1.0}
    if name == "dapo":
        assert updates == [1, 3]
    assert all(torch.isfinite(p).all() for p in params)
    assert any(not torch.equal(a, b) for a, b in zip(before, params, strict=True))
