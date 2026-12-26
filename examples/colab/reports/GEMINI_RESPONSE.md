# ThinkRL GSM8K Code & Experimental Review (`GEMINI_RESPONSE.md`)

- **Reviewer:** Gemini (CPU-only audit; **zero GPU jobs started**)
- **Audited repo/commit:** `ellanorai/ThinkRL`, branch `fix/trainer-audit-colab`, HEAD `cdf8fc2447c5cd277cac7a1e3bd1c9cb05ebb673` (plus diffs of `f0f914c` and `3ad170d`, and `8a35447` file summary)
- **Empirical CPU checks executed:**
  - `CUDA_VISIBLE_DEVICES="" pytest --noconftest -o addopts="" tests/test_algorithms/test_paper_alignment.py tests/test_4060_handoff.py tests/test_gsm8k_trainers.py -v` → **13 passed, 11 skipped** (14.00 s; the 11 skips are caused by hardcoded `"cuda"` in `examples/colab/gsm8k_trainers.py`).
  - Custom CPU-only probe scripts verifying parser/grader edge cases, cache-key collisions, `repetition_penalty=1.1` vs `1.0` sampling distributions, left/right padding, shared `EOS==PAD`, exact hand-computed one-step updates on fixed logits/rewards for 8 algorithms, group size `2` vs `4`, latent crashes, `COPO` gradient conflict, `PPO`/`VAPO` short-wrong vs long-correct advantage inversion, and AdamW momentum drift on zero gradients.

---

## Executive Summary

1. **Do NOT launch the 6-job RTX 4060 queue yet.** The queue is a single-seed (`seed=42`), small-test (`N=250`), legacy-scored reproducibility exercise that **cannot** distinguish algorithmic quality from format-bonus hacking, variance-normalization amplification at `group_size=2`, or seed noise. Even Dr. GRPO's `+23/250` (`+9.2 pp`, `b=47, c=24`) yields an exact two-sided McNemar `p = 0.00855`, which does **not** survive Bonferroni correction across 13 trainers (`0.05 / 13 = 0.00385`), and has zero multi-seed variance estimate.
2. **Real, verified bugs remain at `cdf8fc2`** (several latent under the current flags, several active right now):
   - **Active in benchmark/wiring:** unpinned `AutoModel.from_pretrained` in `gsm8k_trainers.py:backbone()`, stale base-cache keys ignoring grader code/GPU/torch in `base_scores.py:evaluation_key()`, inconsistent negative-dollar/comma/percent rules between legacy and strict grading in `benchmark_gsm8k_lora.py`, hardcoded `base["correct"] != 86` cross-GPU gate in `run_4060.py`, and missing `step_policy` zero-grad guard in `PPO`, `VAPO`, and `KTO` (allowing AdamW momentum drift).
   - **Active in algorithm objectives:** `KTOLoss` does **not** detach its batch-mean baseline `kl_div` (collapsing `batch_size=1, G=2, labels=[1,0]` exactly into `2 × DPO(beta/2)` with no KL anchor, and pulling tied `[1,1]` responses together after drift); `COPOLoss` applies `-alpha * bonus * exp(sample_log_ratio)` without clipping (so `exp(256*0.05) = 362,217×` blowup is possible, and at step 0 when `sample == rejected` and `bonus=1.0`, the net update pushes the **rejected** answer **up** with the exact same magnitude as chosen: `dL/dlogp = [-0.05, -0.05]`); `PPO`/`VAPO` `normalize_actions` turns `r=[0.1, 0.0]` and `r=[1.0, 0.0]` into **identical** normalized advantages (10× format-only amplification) and discounts long CoT so heavily that a 3-token wrong formatted answer beats the first 150 reasoning tokens of a correct 200-token answer.
   - **Latent bugs (triggered by config/flag changes):** `KTOTrainer` omits `padding_side="left"`; `KTOAlgorithm` crashes when `entropy_coef > 0`; `DAPOAlgorithm` omits the causal shift on `entropy_loss` when `entropy_coeff > 0` and uses `prompt + completion` length for overlong punishment; `COPOLoss(loss_type="ipo")` double-applies `beta`; `KTOTrainer` does not unwrap DDP models before `.generate()`; `ReinforcePPTrainer` wastes memory with `output_scores=True` and discards it.
3. **Prior `f0f914c` / `3ad170d` fixes that DO check out on CPU:** `align_values_to_log_probs`, `completion_mask`, `action_rewards`, `normalize_actions`, `local_rollout` (even for `EOS==PAD`), `ReplayBuffer` fixed targets, `REINFORCE.compute_returns` masked-step reset, and explicit `repetition_penalty=1.0` propagation on `GRPOTrainer`, `KTOTrainer`, `ReinforcePPTrainer`, and `STaRTrainer` all pass CPU verification.

---

## Part 1 — Verified Bugs (Code-Confirmed & CPU-Reproduced)

### V1. `KTOLoss` omits stop-gradient and uses in-batch mean as `z_ref` (collapses to DPO)
- **File & function:** `thinkrl/models/loss.py:496-515`, `KTOLoss.forward`
- **Evidence:**
  ```python
  logratios = policy_logps - reference_logps
  if kl_div is None:
      kl_div = logratios.mean()  # NOT detached; computed on the same batch!
  ```
  - **Exact algebra (`B=2`, `labels=[1, 0]`):** `desirable_logratios - kl_div = 0.5*(r0 - r1)` and `kl_div - undesirable_logratios = 0.5*(r0 - r1)`. So `L = -2 * logsigmoid(0.5 * beta * (r0 - r1))`.
  - **CPU measurement (`logratios=[0.2, -0.3]`, `beta=0.1`):**
    - `KTOLoss` grad = `[-0.049375034868717194, 0.049375034868717194]`
    - `2 * DPO(beta=0.05)` grad = `[-0.049375034868717194, 0.049375034868717194]` (bit-exact match).
  - **CPU measurement (tied `[1, 1]` after drift `logratios=[0.2, 0.0]`):**
    - `loss = 0.693160`, `grad = [+0.000124997, -0.000124998]` — **pulls the two tied desirable completions toward equal log-ratio** instead of reinforcing both against a detached `z_0 >= 0` baseline. (This is also why `equal-rewards-rtx3050.json` shows KTO updating on calls 2 and 3!)
- **Consequence:** KTO is **not** running Ethayarajh et al. (2024) KTO. It loses the KL reference anchor `z_0 = max(0, E[KL])` and produces spurious pairwise gradients on tied batches after step 1.
- **Smallest correction:** Estimate `z_0` on unpaired/other-prompt samples with `.detach().clamp_min(0.0)` (or at minimum `kl_div = logratios.mean().detach().clamp_min(0.0)` when `kl_div is None` and document that single-prompt `G=2` is still a coarse estimator).
- **CPU test that fails before correction:**
  ```python
  p = torch.tensor([0.2, -0.3], requires_grad=True)
  r = torch.zeros(2)
  loss, _ = KTOLoss(beta=0.1)(p, r, torch.tensor([1.0, 0.0]))
  loss.backward()
  # True detached z_0 = max(0, mean(0.2, -0.3)) = 0.0 -> grad[0] = -0.1 * sigmoid(-0.02) != -0.049375
  assert not torch.isclose(p.grad[0], torch.tensor(-0.049375035), atol=1e-5)
  ```

### V2. `COPOLoss` uses unclipped `sample_log_ratio.exp()` and exploration gradient overwhelms DPO
- **File & function:** `thinkrl/models/loss.py:837-844`, `COPOLoss.forward`
- **Evidence:**
  ```python
  bonus = cfn_model(sample_features).norm(dim=1) / self.cfn_output_dim**0.5
  exploration_loss = -self.alpha * (bonus * sample_log_ratio.exp()).mean()
  ```
  - **CPU measurement (step 0, `policy == ref`, `beta=0.1`, `alpha=0.1`, `bonus=1.0`):**
    - `sample == chosen`: `dL/d(chosen, rejected) = [-0.15, +0.05]` → update pushes chosen `+0.15`, rejected `-0.05` (3× asymmetry).
    - `sample == rejected`: `dL/d(chosen, rejected) = [-0.05, -0.05]` → **update pushes the REJECTED answer UP (`+0.05`) at the exact same strength as the CHOSEN answer (`+0.05`)!**
    - On a 256-token sequence with `+0.05` per-token log-prob shift: `exp(256 * 0.05) = 362,217.5×`!
  - In addition, `thinkrl/algorithms/copo.py:290-292` appends `eos` during `score_responses`, whereas `create_preference_pairs` (`copo.py:369,378`) does **not** append `eos` if a generation truncated at 256 tokens — so RM scoring, CFN feature extraction, and policy loss can see different strings on truncated outputs.
- **Consequence:** Whenever the unranked draw `generated[0]` happens to be a bad response, the COPO bonus cancels or reverses the DPO preference signal; after small policy drift, unclipped sequence-level importance ratios can explode gradients until `clip_grad_norm` saturates every step on noise.
- **Smallest correction:** Clamp `sample_log_ratio` (or apply length-normalized / PPO-style clipping) and log `bonus`, `sample_log_ratio`, `dpo_grad_norm`, and `exp_grad_norm` separately; optionally use stop-gradient / lower `alpha` scaled to `beta` (e.g., `alpha << 0.5 * beta`).
- **CPU test that fails before correction:**
  ```python
  p = torch.tensor([0.0, 20.0], requires_grad=True)
  loss, _ = COPOLoss(beta=0.1, alpha=0.1, cfn_output_dim=20)(
      p, torch.zeros(2), torch.ones(1, 20), torch.nn.Identity(), 1, p[1:2]
  )
  loss.backward()
  assert torch.isfinite(p.grad).all() and p.grad.abs().max() < 10.0  # fails: exp(20)=4.85e8
  ```

### V3. `COPOLoss(loss_type="ipo")` double-multiplies by `beta`
- **File & function:** `thinkrl/models/loss.py:826-832`, `COPOLoss.forward`
- **Evidence:** `logits = self.beta * (chosen_logratios - rejected_logratios)`, then line 832 computes `((logits - 1 / (2 * self.beta)) ** 2).mean()`. Compare `IPOLoss` (`loss.py:1066-1071`), which uses unscaled `chosen_logratios - rejected_logratios - 1 / (2 * tau)`.
- **CPU measurement (`beta=0.1`, `tau=0.1`, `policy=ref=0`):** `COPOLoss(ipo)` grad = `[-1.0, +1.0]` vs `IPOLoss` grad = `[-10.0, +10.0]` (**10× factor error**, and target log-odds gap becomes `1/(2*beta^2) = 50` instead of `5`!).
- **Consequence:** Latent bug if `loss_type="ipo"` is selected (not active in default `"sigmoid"` run).
- **Smallest correction:** Use `(chosen_logratios - rejected_logratios - 1 / (2 * self.beta)) ** 2`.
- **CPU test that fails before correction:** Assert `COPOLoss(beta=0.1, alpha=0.0, loss_type="ipo")` gradient matches `IPOLoss(tau=0.1)` gradient on `policy=ref=0`.

### V4. `gsm8k_trainers.py:backbone()` omits `revision=args.model_revision` and hardcodes `"cuda"`
- **File & function:** `examples/colab/gsm8k_trainers.py:95-107, 134, 141` (`fit` / `backbone`)
- **Evidence:**
  ```python
  def backbone():
      return AutoModel.from_pretrained(args.model, torch_dtype=torch.float32).requires_grad_(False).to("cuda")
  ```
  - Does **not** pass `revision=args.model_revision`, unlike `benchmark_gsm8k_lora.py:274` (`AutoModelForCausalLM.from_pretrained(args.model, revision=args.model_revision, ...)`).
  - Hardcodes `.to("cuda")` on lines 97, 102, 107, 134, 141, forcing `tests/test_gsm8k_trainers.py` to skip 11 of 17 trainers on CPU (verified: `13 passed, 11 skipped`).
- **Consequence:** `PPO`, `VAPO`, and `COPO` can silently load a different backbone revision than the pinned policy model (`7ae55760...`) if upstream `main` updates; 11 trainers lose CPU regression coverage.
- **Smallest correction:** Pass `revision=args.model_revision` (default `"main"` when absent) and replace `"cuda"` with `device = next(model.parameters()).device`.
- **CPU test that fails before correction:** Run `fit(...)` with `model=local_dir, model_revision="rev_stub"` under a monkeypatched `AutoModel.from_pretrained` asserting `kwargs.get("revision") == "rev_stub"`, and run `test_lora` on CPU without the `cuda` skip list.

### V5. `base_scores.py:evaluation_key()` omits grader identity, `torch`, and `gpu`
- **File & function:** `examples/colab/base_scores.py:7-22`, `evaluation_key`
- **Evidence:** Keys are `['data_revision', 'dataset', 'dtype', 'eval_batch_size', 'lm_eval', 'model', 'model_revision', 'prompt_sha256', 'protocol', 'rows', 'scoring', 'transformers', 'version']`.
  - CPU probe confirmed `k1 == k2` when changing `gpu` (`RTX 3050` → `RTX 4060`) and `torch` (`2.7.1+cu126` → `2.9.0`), and no hash/version of `grade()` / `extract_answer()` exists in the key.
- **Consequence:** Editing parser/grader logic silently reuses stale cached base scores from the old parser; cross-GPU/torch fp16 drift is masked when `--base-mode auto` hits cache, whereas `--base-mode fresh` can trip `run_4060.py:89` (`if result["base"]["correct"] != 86: raise ValueError(...)`).
- **Smallest correction:** Add a `grader_sha256` (hash of `extract_answer`/`grade` source or explicit `grader_version`), plus `torch` and `eos_token` to `evaluation_key`. Relax `run_4060.py:89` when comparing fresh runs on a new GPU (log base delta explicitly instead of hard-failing at `!= 86`).
- **CPU test that fails before correction:** Build two reports differing only in `torch` version or a monkeypatched `grader_version`; assert `evaluation_key(r1) != evaluation_key(r2)`.

### V6. Parser/grader bugs & legacy-vs-strict inconsistencies
- **File & function:** `examples/colab/benchmark_gsm8k_lora.py:37-65`, `extract_answer`, `grade`
- **Empirical CPU results (18 crafted outputs, target `"42"` unless noted):**

| Case | Output | `extract_answer` | Legacy `(c, f)` | Strict `(c, f)` | Issue |
|---|---|---|---:|---:|---|
| `correct_num_in_wrong_reasoning` | `"Let me check: 42 + 10 = 99... Total = 99"` | `('99', False)` | `(0, 0)` | `(0, 0)` | OK |
| `correct_num_at_end_wrong_reasoning` | `"2 * 3 = 100. Therefore there are 42."` | `('42', False)` | **`(1, 0)`** | `(0, 0)` | Fallback accepts incidental final number |
| `wrong_formatted_answer` | `"21 + 21 = 42. So #### 43"` | `('43', True)` | `(0, 1)` | `(0, 0)` | Format bonus on wrong answer |
| `wrong_formatted_trailing_correct` | `"#### 43\nActually wait, it is 42."` | `('43', True)` | `(0, 1)` | `(0, 0)` | Ignores trailing self-correction |
| `bare_number` | `"42"` | `('42', False)` | **`(1, 0)`** | `(0, 0)` | Accepts bare number with no CoT |
| `short_format_only_wrong` | `"#### 5"` | `('5', True)` | **`(0, 1)`** | **`(0, 1)`** | Strict also sets `f=1` for 6-char wrong answer! |
| `short_format_only_lucky` | `"#### 42"` | `('42', True)` | **`(1, 1)`** | **`(1, 1)`** | Lucky short answer gets full `1.1` |
| `missing_eos_trailing_text` | `"Reasoning...\n#### 42\nWait let me verify: 42 + 1 = 43"` | `('42', True)` | `(1, 1)` | `(0, 0)` | Strict penalizes post-marker text |
| `repeated_markers_wrong_last` | `"#### 42\n#### 43"` | `('43', True)` | `(0, 1)` | `(0, 1)` | Takes last marker |
| `repeated_markers_correct_last` | `"#### 43\n#### 42"` | `('42', True)` | `(1, 1)` | `(1, 1)` | Takes last marker |
| `neg_dollar_a` (tgt `-5`) | `"#### -$5"` | `('-5', True)` | **`(1, 1)`** | **`(0, 0)`** | **Contradiction:** legacy accepts, strict rejects |
| `neg_dollar_b` (tgt `-5`) | `"#### $-5"` | `('-5', False)` | **`(1, 0)`** | **`(1, 1)`** | **Contradiction:** legacy misses marker, strict accepts |
| `malformed_comma` (tgt `123`) | `"#### 1,2,3"` | `('123', True)` | **`(1, 1)`** | `(0, 0)` | `[\d,]+` allows malformed commas |
| `percent_sign` (tgt `42`) | `"#### 42%"` | `('42', True)` | `(1, 1)` | `(0, 0)` | `parse_decimal` strips `%`; strict regex forbids it |
| `leading_dot` (tgt `0.5`) | `"#### .5"` | `('5', False)` | `(0, 0)` | `(0, 0)` | Regex drops `.` and parses `5`! |
| `date_fallback_neg` (tgt `-5`) | `"On 2024-01-05"` | `('-5', False)` | **`(1, 0)`** | `(0, 0)` | Parses `-05` from date as `-5`! |
| `marker_with_text_then_num` | `"#### abc\n42"` | `('42', False)` | `(1, 0)` | `(0, 0)` | Invalid marker falls back to last number |

- **Consequence:** `legacy` vs `strict` disagree even on valid formatting (`#### -$5`, `#### $-5`), `leading_dot` silently turns `.5` into `5`, `date_fallback` parses `-05` as `-5`, and `malformed_comma` accepts `1,2,3`. Worse, **even `strict` marks `"#### 5"` as `format=1`** (a 6-char answer with zero reasoning).
- **Smallest correction:** Unify sign/currency regex (`[+-]?\$?|\$?[+-]?`), enforce `\d{1,3}(?:,\d{3})+|\d+` in both modes, add optional leading-dot decimals `(?:\d+\.\d+|\.\d+|\d+)`, and guard fallback number extraction against hyphenated dates.
- **CPU test that fails before correction:** Parametrize `grade("#### -$5", "-5", strict=True) == (1, 1)`, `grade("#### $-5", "-5", strict=False) == (1, 1)`, `grade("#### 1,2,3", "123", strict=False) == (0, 0)`, `extract_answer("#### .5") == ("0.5", True)`, `grade("On 2024-01-05", "-5", strict=False) == (0, 0)`.

### V7. Missing zero-gradient optimizer guard (`step_policy`) in `PPO`, `VAPO`, and `KTO`
- **Files & functions:**
  - `thinkrl/algorithms/ppo.py:362-372`, `PPOAlgorithm.training_step`
  - `thinkrl/algorithms/vapo.py:424-434`, `VAPOAlgorithm.training_step`
  - `thinkrl/algorithms/kto.py:194-205`, `KTOAlgorithm.training_step`
- **Evidence:** Unlike `GRPO`, `Dr.GRPO`, `GSPO`, `RLOO`, `REINFORCE`, and `REINFORCE++` (which call `step_policy`), `PPO`, `VAPO`, and `KTO` call `self.optimizer.step()` unconditionally after `clip_grad_norm_`.
- **CPU measurement:** After one non-zero AdamW step (`lr=1e-2, wd=0`), calling `clip_grad_norm_` + `optimizer.step()` on an **all-zero gradient** moved weights by **`0.006701`** solely from first-moment (`m_t`) momentum decay.
- **Consequence:** Even on tied-zero batches (e.g., `r=[0, 0]` at step 0 or zero-grad critic), AdamW continues moving weights from stale momentum.
- **Smallest correction:** Replace manual `clip_grad_norm_` + `optimizer.step()` with `step_policy(model, optimizer, clip_grad_norm)` (and guard `value_optimizer` similarly).
- **CPU test that fails before correction:** Run 1 non-zero step, then 1 `training_step` with zero reward / zero gradient; assert weights remain bit-identical.

### V8. `KTOTrainer` omits `padding_side="left"` (latent right-padding generation bug) and `unwrap_model`
- **File & function:** `thinkrl/training/kto_trainer.py:142-148, 314`, `KTOTrainer.train`, `KTOTrainer.make_experience`
- **Evidence:** `RLHFDataLoader(..., padding_side=None)` inherits `tokenizer.padding_side` (default `"right"` on standard tokenizers).
- **CPU measurement:**
  - `create_rlhf_collate_fn(tok_default, padding_side=None)` produced `[[1, 1, 0, 0], [1, 1, 1, 1]]` (right-padded).
  - On a tiny `LlamaForCausalLM`: left-padded last-position log-prob diff vs unpadded = **`2.38e-7`**; right-padded diff = **`1.57e-1`** (**660,000× larger error**!).
  - (Not active in `benchmark_gsm8k_lora.py` only because line 206 sets `tok.padding_side = "left"` externally.)
  - Line 314 also calls `self.algorithm.policy_model.generate(...)` without `unwrap_model(...)`, breaking DDP.
- **Smallest correction:** Pass `padding_side="left"` to `RLHFDataLoader` and wrap `policy = unwrap_model(self.algorithm.policy_model)` before `.generate()`.
- **CPU test that fails before correction:** Construct `KTOTrainer` with a default right-padded tokenizer and a 2-prompt batch of unequal lengths; assert prompts passed into `generate` have `attention_mask[0, -1] == 1`.

### V9. `KTOAlgorithm` crashes when `entropy_coef > 0` (latent)
- **File & function:** `thinkrl/algorithms/kto.py:165-169`, `KTOAlgorithm.compute_loss`
- **Evidence:** Passes HuggingFace output dict `outputs` directly to `self.entropy_fn(outputs, action_mask=token_mask)` (also missing causal shift).
- **CPU measurement:** Crashed with **`AttributeError: 'dict' object has no attribute 'softmax'`**.
- **Smallest correction:** Extract `logits = outputs["logits"]` (handling `Actor` tuple as in `ppo.py:316-326`) and call `self.entropy_fn(logits[:, :-1], action_mask=token_mask[:, 1:])`.
- **CPU test that fails before correction:** Run `KTOAlgorithm(config=KTOConfig(entropy_coef=0.1)).compute_loss(batch)`.

### V10. `DAPOAlgorithm` omits causal shift in `entropy_loss` and includes prompt in overlong penalty (latent)
- **File & function:** `thinkrl/algorithms/dapo.py:365, 402`, `DAPOAlgorithm.compute_loss`
- **Evidence:**
  - Line 402: `self.entropy_loss_fn(logits, action_mask=combined_mask)` — missing `[:, :-1]` / `[:, 1:]` shift!
  - Line 365: `seq_lengths = attention_mask.sum(dim=-1)` — counts **prompt + completion**, not completion tokens `(labels != -100).sum(dim=-1)`.
- **CPU measurement:**
  - With skewed logits placed at terminal position `t=3` (no next token predicted) and uniform logits everywhere else (`H = log 2`): buggy `entropy_loss = -0.034657` vs correct shifted **`-0.069315`** (off by **2×**).
  - With `max_len=4, cache_len=2`, 2 prompt + 2 completion tokens: buggy penalty = **`[-1.0, -1.0]`** vs correct completion-only **`[0.0, 0.0]`**.
- **Smallest correction:** Shift `logits[:, :-1], action_mask=combined_mask[:, 1:]` and compute `seq_lengths = (labels != -100).sum(dim=-1)`.
- **CPU test that fails before correction:** Run the two exact assertions above.

### V11. Minor verified defects (low severity / hygiene)
- **`thinkrl/algorithms/ppo.py:338` (`PPOAlgorithm.compute_loss`):** Logs `mean_advantage: advantages.mean()` over full `[B, T]` including masked prompt/padding zeros (unlike `vapo.py:409`, which uses `advantages[token_mask].mean()`).
- **`thinkrl/training/reinforce_pp_trainer.py:444-445` (`ReinforcePPTrainer.make_experience`):** Passes `return_dict_in_generate=True, output_scores=True` and immediately discards `outputs.scores`, wasting substantial RAM/VRAM on long rollouts.
- **`examples/colab/benchmark_gsm8k_lora.py:323` (`reward_fn`):** `stats["groups"] += 1` assumes `batch_size == 1`; if `batch_size > 1`, `mixed_group_rate` silently reports mixed-*batch* rate.
- **`examples/colab/benchmark_gsm8k_lora.py:244-246`:** Does not persist decoded `answers` (or `base_strict` in `results.json`), preventing post-hoc verification of incidental numbers (e.g., why VAPO got `94/250` with `0%` `####`).
- **`examples/colab/check_equal_rewards.py:72-73`:** `GenerationConfig` omits explicit `repetition_penalty=1.0` (only works via library default in `transformers==4.51.3`) and tests `group_size=4, max_new_tokens=4` instead of the `run_4060.py` config (`group_size=2, max_new_tokens=256`).
- **`thinkrl/training/grpo_trainer.py:463-466` (plus `kto_trainer.py`, `reinforce_pp_trainer.py`):** Explicitly passing scalar `eos_token_id=tokenizer.eos_token_id` overrides Qwen2.5's list `eos_token_id=[151645, 151643]` (train and eval *do* match on `<|im_end|>` = `151645`, so this is consistent, though `<|endoftext|>` = `151643` will not stop generation).

---

## Part 2 — Generation Config, Padding & Hand-Computed Gradient Audit

### 2a. Sampling distribution vs `get_log_probs` (CPU verified on tiny `LlamaForCausalLM`)
- `model.generation_config.repetition_penalty = 1.1` **omitted** in `generate()`: `max |p_raw - p_gen| = 0.000504` (confirms mismatch in `8a35447` when omitted).
- `repetition_penalty = 1.1` passed explicitly: `max |p_raw - p_gen| = 0.000504`.
- `repetition_penalty = 1.0` passed explicitly (`3ad170d` fix): `max |p_raw - p_gen| = 3.73e-9` (exact float32 match!).
- `rollout_masks.local_rollout` with **shared `EOS == PAD == 1`**:
  - Prompt `[1, 3, 4]` (`pmask=[0,1,1]`), gen `[5, 1, 1, 7]` → `labels = [-100, -100, -100, 5, 1, -100, -100]`, `attn = [0, 1, 1, 1, 1, 0, 0]`. Keeps the **first** EOS and masks all subsequent pad/garbage tokens cleanly.

### 2b. Exact one-step `dL / d(log p_t)` on fixed uniform logits (`V=2`, `B=2`, `L=2` completion tokens)
For uniform logits, `log p = -log 2`, `d(log p)/d(logit_target) = +0.5`. Negative `dL/dlogp` pushes token probability **UP**.

| Method (benchmark config) | `zero [0,0]` | `tie_pos [1,1]` | `mixed [1,0]` | `fmt_only [0.1,0]` | `swapped [0,1]` | Updates on tied group after drift? |
|---|---:|---:|---:|---:|---:|---|
| **Dr.GRPO** (`G=2, max_len=256, kl=0`) | `0` | `0` | `[-0.000977, +0.000977]` | `[-0.000098, +0.000098]` | `[+0.000977, -0.000977]` | **No** (mean-centered, no KL/ent) |
| **GRPO** (`G=2, beta=0.04`) | `0` | `0` | `[-0.25, +0.25]` | **`[-0.25, +0.25]`** | `[+0.25, -0.25]` | **Yes** (`beta=0.04` KL pulls to ref) |
| **GSPO** (`G=2, beta=0.0`) | `0` | `0` | `[-0.25, +0.25]` | **`[-0.25, +0.25]`** | `[+0.25, -0.25]` | **No** (`beta=0`, no KL) |
| **DAPO** (`G=2, beta=0.0`) | `0` | `0` | `[-0.25, +0.25]` | **`[-0.25, +0.25]`** | `[+0.25, -0.25]` | **No** (`valid_mask` skips zero-var) |
| **RLOO** (`K=2, kl=0.05`) | `0` | `0` | `[-0.50, +0.50]` | `[-0.05, +0.05]` | `[+0.50, -0.50]` | **Yes** (`kl=0.05` differs per sample) |
| **REINFORCE** (`none, kl=0`) | `0` | `[-0.50, -0.50]` | `[-0.50, 0.00]` | **`[-0.05, 0.00]`** | `[0.00, -0.50]` | **Yes** on `[1,1]` (no baseline!) |
| **REINFORCE++** (`baseline, G=2, kl=0.1`) | `0` | `0` | `[-0.25, +0.25]` | **`[-0.25, +0.25]`** | `[+0.25, -0.25]` | **Yes** (`kl_loss_coeff=0.1` `k2` KL) |
| **KTO** (`beta=0.1, ld=lu=1`) | `0` | `0` | `[-0.05, +0.05]` | `0` (`0.1 < 0.5`) | `[+0.05, -0.05]` | **Yes** (V1 non-detached batch mean!) |

*Note:* Every sign and magnitude above matches hand derivation (e.g., Dr.GRPO `= -0.5 / (2 * 256) = -0.0009765625`; GRPO `= -1.0 / (2 * 2) = -0.25`; RLOO `= -1.0 / 2 = -0.5`). **When a tied group *should* still update:** (1) any algorithm with active KL regularization (`GRPO`, `RLOO`, `REINFORCE++`, `PRIME`) when `policy != ref`; (2) `REINFORCE` with `baseline="none"` on identical positive rewards; (3) `VAPO` on identical positive rewards (`r >= 0.99` triggers `lm_loss`) or non-zero critic residuals; (4) `PPO` on non-zero critic residuals. Tied groups should **never** step in `Dr.GRPO` (`kl=0`), `GSPO` (`beta=0`), or `DAPO` (`beta=0`).

### 2c. Key algorithmic comparisons
- **Dr.GRPO length denominator (`dr_grpo.py:197`):** `loss * token_mask.sum() / (labels.size(0) * cfg.max_completion_length)`. Verified constant per-token gradient across lengths:
  - `L=2`: Dr.GRPO `0.000977/tok` (`sum=0.001953`) vs GRPO `0.250000/tok` (`sum=0.500000`) — **256× larger** on GRPO!
  - `L=128`: Dr.GRPO `0.000977/tok` (`sum=0.125`) vs GRPO `0.003906/tok` (`sum=0.500`).
  - `L=256`: Dr.GRPO `0.000977/tok` (`sum=0.250`) vs GRPO `0.001953/tok` (`sum=0.500`).
- **Group size `2` vs `4` advantage scaling (CPU verified):**
  - `G=2, r=[1.0, 0.0]` → Dr.GRPO `[+0.5, -0.5]`; GRPO/GSPO/DAPO **`[+1.0, -1.0]`**.
  - `G=2, r=[0.1, 0.0]` → Dr.GRPO `[+0.05, -0.05]`; GRPO/GSPO/DAPO **`[+1.0, -1.0]`** (**10× format-only amplification**!).
  - `G=4, r=[1.0, 0, 0, 0]` → Dr.GRPO `[+0.75, -0.25, -0.25, -0.25]`; GRPO `[+1.7321, -0.5774, -0.5774, -0.5774]`.
  - `G=4, r=[0.1, 0, 0, 0]` → Dr.GRPO `[+0.075, -0.025, -0.025, -0.025]`; GRPO **`[+1.7321, -0.5774, -0.5774, -0.5774]`**.
  - `G=4, r=[1.1, 0.1, 0, 0]` → Dr.GRPO `[+0.8, -0.2, -0.3, -0.3]`; GRPO `[+1.7253, -0.4313, -0.647, -0.647]`.
  - **Crucial AdamW caveat:** While `Dr.GRPO` and `RLOO` preserve the 10:1 reward ratio in the *gradient*, AdamW divides each parameter's update by `sqrt(v_t)`. Across a long streak of `[0.1, 0.0]` groups, AdamW partially re-normalizes small gradients back toward `±lr`.
- **GSPO sequence ratio (`loss.py:1495-1505`):** Length-normalized geometric mean `exp(mean_t log(pi/pi_old))` with asymmetric clip `[1-3e-4, 1+4e-4]` operates cleanly per sequence. Matches arXiv:2507.18071 on-policy step 0; note that tight `3e-4 / 4e-4` clipping only activates on multi-epoch/multi-minibatch updates (`n_epochs > 1`).
- **DAPO filtering (`dapo.py:269-276, 514-525`):** DDP-safe zero-variance masking skips optimizer steps cleanly when `valid_tokens == 0`, preventing AdamW drift.
- **REINFORCE++ normalization (`reinforce_pp.py:296-303`):** **At `batch_size=1, group_size=2`, the "global" batch IS a single group of 2 samples**, so `_global_statistics` degenerates into **local per-group z-score normalization** — losing the paper's defining distinction from GRPO (except for `k2` KL penalty `0.1`).
- **PPO / VAPO step-0 ratio and advantage inversion (CPU verified):**
  - At `n_epochs=1, batch_size=64` with 2 samples per step: `ratio_mean = 1.0000`, `clip_frac = 0.0000` (clipping **cannot** constrain step 0!).
  - **Equal-length `L=10` PPO with zero-init critic:**
    - `r=[0.1, 0.1]` → normalized `[-1.440, +1.695]` (**decay alone turns identical wrong answers into strong positive/negative updates!**).
    - `r=[0.1, 0.0]` and `r=[1.0, 0.0]` → **identical** normalized advantages `seq0 ∈ [+0.480, +1.548]`, `seq1 = -0.971`.
  - **Short-wrong (`L=3, r=0.1`) vs long-correct (`L=200, r=1.1`):**
    - `PPO` (`gamma=0.99, lambda=0.95`): short-wrong raw `[0.0885, 0.0941, 0.1000]` → **normalized mean `+0.008`** vs long-correct first 150 tokens **normalized mean `-0.417`** (raw `t=0`: `0.000005`, `t=100`: `0.002535`).
    - `VAPO` (`alpha=0.05, gamma=1.0`): `lambdas = [0.0, 0.9]`; short-wrong norm mean `-0.127` vs long-correct first 150 norm mean **`-0.322`**. Unlike PPO, VAPO's `lm_loss_coeff=0.1` triggers **only** on `r >= 0.99` (`[False, False, True, True]` for `[0.0, 0.1, 1.0, 1.1]`), protecting correct answers.

---

## Part 3 — Benchmark Design Choices & Paper-Audit Classification

Separating **implementation errors** from **reduced training budget / benchmark design choices**:

| Item | Classification | Detail |
|---|---|---|
| `f0f914c` critic shift, left-pad `action_rewards`, masked `normalize_actions` | **Previously implementation error → now fixed** | Verified against PPO Eqs. 7, 11–12 & VAPO Sec. 4–5. |
| `VAPO` omitting value pretraining & using `batch_size=2, n_epochs=1` | **Reduced training budget** | Paper uses pretrained critic and large multi-minibatch PPO passes; zero-init head is a reasonable mitigation, not a bug. `VAPOConfig.value_lr=2e-6` vs `PPOConfig.value_lr=None` (`2e-5`) creates a **10× critic-LR asymmetry** between PPO and VAPO in `gsm8k_trainers.py`. |
| `COPO` RM trained on 128 synthetic ±1 pairs (identical CoT) | **Benchmark design choice** | No held-out RM validation; frozen 0.5B backbone + linear head sees almost no discriminative signal between wrong CoT and right CoT, only `±1` at the last token. Also `cfn_batch_size=2` runs up to `200` CFN AdamW steps *per iteration* (~25k CFN updates in 128 iters). |
| `COPO` unclipped `exp(sample_log_ratio)` & bonus vs DPO ratio | **Implementation / stability gap** | Matches Eq. 16 algebraically at `t=0`, **but** unclipped importance ratio violates safe optimization practice and lets exploration reverse DPO when `sample == rejected`. |
| `REINFORCE` `baseline_type="none"` | **Valid per Williams (1992), risky with `+0.1` bonus** | Unbiased high-variance; with positive reward on wrong formatted responses (`+0.1`), every wrong formatted sample receives strictly positive reinforcement (`dL/dlogp = -0.05`). |
| `format_bonus = +0.1` on wrong answers | **Benchmark design choice** | Confounds formatting with reasoning; switching to `strict` training changes both parser and bonus. **Isolate by keeping the same numeric parser and setting `format_bonus = 0.0`.** |
| `group_size = 2, prompts_per_step = 1` | **Benchmark design choice** | Maximally hurts `REINFORCE++` (collapses global norm to local `G=2` norm), amplifies variance-normalized format-only ties (`GRPO`/`GSPO`/`DAPO`/`PPO`), and makes `KTO` behave like single-pair `DPO`. |
| `eval_size = 250`, single `seed = 42`, repeated inspection | **Benchmark design choice** | Single-run binomial SE at `34.4%` is `±3.00 pp` (95% CI `±5.89 pp`); Bonferroni across 13 trainers requires `p < 0.00385`. |
| Legacy `####` fallback parser + `base_scores` cache | **Benchmark design choice + V5/V6 bugs** | Accepting incidental last numbers inflates scores and hides format collapse (e.g., VAPO `94/250` at `0%` `####`). |

---

## Part 4 — Hypotheses (Plausible, NOT Yet Proven)

1. **H1 (Format shortcut in PPO & REINFORCE):** PPO (`50` correct / `184` formatted → `>=134` wrong format-only) and REINFORCE (`40` / `177` → `>=137` wrong format-only) collapsed to `~7`-char outputs with `100%` format compliance. Our CPU math shows *exact mechanisms* (PPO decay + whitening giving short-wrong `+0.008` vs long-correct first 150 tokens `-0.417`; REINFORCE zero baseline pushing `+0.1` wrong responses up). **Not yet causally proven** without an ablation holding parser/seed/sampling fixed and setting `format_bonus = 0.0`.
2. **H2 (Why VAPO jumped `0 → 94` with `0%` `####`):** Probably a combination of (a) critic alignment fix + zero-init head, (b) `lm_loss_coeff=0.1` anchoring only `r >= 0.99`, and (c) the legacy fallback parser scoring `\boxed{...}` or trailing numbers (consistent with `avg_chars = 690.7`). **Cannot be verified** because historical decoded outputs were not saved.
3. **H3 (Why COPO collapsed `24 → 6`):** Most likely driven by (a) exploration gradient pushing `sample == rejected` **up** (`+0.05` net) when `bonus ≈ 1.0`, (b) unclipped `exp(sample_log_ratio)` variance after step 1, and/or (c) a poorly generalizing 128-pair synthetic RM flipping preference order on real generations. Must be tested on held-out RM pairs and fixed-trajectory gradient norms before touching policy training.
4. **H4 (Why Dr.GRPO hit `109/250`):** Likely benefited from preserving the `10:1` ratio between `[1,0]` and `[0.1,0]` (no std division), constant per-token length denominator (no short-response inflation), and `kl=0` allowing faster movement on 128 prompts. **Not statistically separated** from random seed luck (`p = 0.00855` unadjusted, `> 0.00385` Bonferroni) or from the `1.5B` run (properly excluded).

---

## Part 5 — What Remains Uncertain

1. **Multi-seed variance** for all 13 trainers (only `seed=42` exists).
2. **Exact paired discordant counts `(b, c)`** against base for every trainer other than Dr.GRPO (needed for proper McNemar tests).
3. **Actual contents** of historical decoded responses for `VAPO` (`94/250`, `0%` `####`), `PPO` (`19/250`, `7.1` chars), `REINFORCE` (`11/250`, `7.3` chars), and `COPO` (`6/250`).
4. **Held-out accuracy and order symmetry** of the trained `COPO` `RewardModel` on real on-policy Qwen2.5-0.5B generations (and whether `orig_chosen` is ranked above `orig_rejected` out-of-sample).
5. **Whether `Qwen2.5-0.5B-Instruct` exhibits paraphrase/pretraining contamination** on the 250 GSM8K test items (loader only checks exact normalized question strings).
6. **Hardware/dtype nondeterminism** between RTX 3050 (`PyTorch 2.7.1+cu126`) and the separate RTX 4060 machine in `float16`.
7. **Magnitude of AdamW's second-moment re-normalization** on `Dr.GRPO` / `RLOO` when `[0.1, 0.0]` groups dominate early training.

---

## Part 6 — Cheapest Checks & Minimal Validation Plan (No Final Test Leakage)

### Step 1: Fix verified bugs + expand CPU tests (minutes, zero GPU)
1. Fix **V1–V10** (prioritize `V4` pinning + CPU device, `V5` cache key, `V6` unified regex, `V7` `step_policy` in PPO/VAPO/KTO, `V2` `sample_log_ratio` clamping, `V1` detached `z_ref`).
2. Add the failing-before-fix CPU unit tests listed in Part 1 to `pytest`, and remove the `"cuda"` hardcode so all **17/17** trainers run on CPU in `test_gsm8k_trainers.py`.
3. Add a **single-batch, fixed-trajectory diagnostic** (CPU or 30 s GPU):
   - **COPO RM check:** Split the 128 synthetic pairs (e.g., 96 train / 32 held-out) AND evaluate on 32 train-prompt on-policy completions (right vs wrong, **and reversed pair order**). Do not train COPO policy until held-out RM accuracy exceeds chance reliably (say `>= 75%` on real rollouts).
   - **COPO gradient ratio check:** On fixed `(chosen, rejected, sample)` trajectories, print `||grad_DPO||` vs `||grad_exploration||` and `sample_log_ratio` distribution before launching rollouts.
   - **PPO/VAPO step-0/step-1 check:** On 4 training prompts, dump `old_values`, `returns`, `raw_adv`, `norm_adv` (split by short vs long, correct vs format-only), `ratio_mean`, `clip_frac` after step 1, and critic explained variance.

### Step 2: Small **training-only** pilot (only after Step 1 passes)
- Carve a **held-out dev split from GSM8K `train`** (e.g., 100 dev questions; **never touch the 250 test questions** during tuning).
- Test the **single isolated ablation** that matters most: `format_bonus ∈ {0.0, 0.1}` keeping the **exact same unified parser**, on `PPO`, `REINFORCE`, and `Dr.GRPO` (e.g., 64–128 train prompts, **2–3 seeds**, `group_size=4`).
- **Save decoded completions** to JSONL for every eval pass and log: mean/p50/p95 token length, repeated-answer rate, valid-EOS rate, format-only reward count, strict vs legacy accuracy on the *same* strings, `grad_norm`, `approx_kl`, `clip_frac`, and `mixed_group_rate`.

### Step 3: Which existing scores remain usable — and what the 6-job RTX 4060 queue resolves
- **Still usable as valid observations under their documented protocols:**
  - `IPO` (`69/250`), `ORPO` (`81/250`) — trained from fixed pairs (no `generate()` penalty mismatch).
  - `Dr.GRPO` (`109/250`, `3ad170d`) — matched sampling (`temp=1, top_k=0, top_p=1, rep_penalty=1`), zero dropout, explicit KL=0.
  - `PPO` (`19/250`), `VAPO` (`94/250`), `REINFORCE` (`11/250`), `COPO` (`6/250`) — valid observations under `f0f914c` (already used explicit `rep_penalty=1.0` on the shared path), subject to the caveats in Part 1–3 (`V1/V2/V6/V7`).
  - Old `DAPO` (`102`), `GRPO` (`95`), `GSPO` (`93`), `RLOO` (`92`), `REINFORCE++` (`86`), `KTO` (`76`) — valid **only** under the old `repetition_penalty=1.1` protocol (`8a35447`), **not** comparable at matched sampling.
- **What running the 6-job RTX 4060 queue (`cdf8fc2`) WOULD resolve:**
  - Only whether those 6 trainers run cleanly end-to-end at `repetition_penalty=1.0` on an RTX 4060 and how their single-seed `legacy` + `strict` scores compare against the old `rep_penalty=1.1` numbers (plus capturing `format_only` counts).
- **What it would NOT resolve (and why we should hold off):**
  - It will **not** fix `KTO` (`V1`), `base_scores` (`V5`), or parser bugs (`V6`); it will **not** measure multi-seed variance, save decoded responses, isolate `format_bonus`, or lift `REINFORCE++` out of its `G=2` single-group degeneration. Fix `V1`, `V5`, `V6`, `V7` and save decoded outputs **before** spending any GPU hours on a full queue.
