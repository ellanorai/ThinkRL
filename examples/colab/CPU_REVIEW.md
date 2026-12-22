# GSM8K CPU review of cdf8fc2

The review covered the code, the recorded scores and CPU calculations. It did not train or evaluate Qwen on a GPU. A passing test checks a specific property. It does not predict the next test score.

## Findings and decisions

| Finding | Verdict | Change or limitation |
|---|---|---|
| V1. KTO reference | Confirmed. The old mixed pair reduced to a scaled DPO objective. The proposed log-sigmoid test was incomplete. | Implemented [KTO equation 8](https://arxiv.org/pdf/2402.01306) with the weighted sigmoid loss averaged over examples. The KL estimate is detached and nonnegative. The online trainer uses its own sampled completions to estimate the mean log ratio. Two samples give a noisy estimate. The loss also accepts an external estimate. Same-label batches can legitimately update both samples. |
| V2. COPO exploration | The example gradient is correct. A high importance ratio did not necessarily occur. | A CPU test reproduces both derivatives of -0.05 for a rejected draw with unit bonus and ratio. A configurable cap of 10 limits extreme weights before exponentiation. This is a stability choice beyond [COPO equation 17](https://arxiv.org/pdf/2501.12735). It does not change that unit-ratio example. Reward scoring now preserves truncation instead of adding a stop token to only one view of the answer. |
| V3. COPO with IPO | Confirmed, inactive in the original sigmoid run. | Apply the IPO target to the unscaled log-ratio gap. At beta 0.1 and zero gap the gradients are -10 and +10. |
| V4. Backbone revision and device | Confirmed risk. The old files do not show whether weights actually differed. | Use the resolved policy revision for the separate backbone and the device of the policy. All 17 trainer integration tests can run on the CPU with small local models. |
| V5. Cached base | Confirmed risk. The old cache intentionally allowed reuse across devices. | Cache version 2 includes grader version, EOS, GPU name and PyTorch build. Each 4060 queue has its own cache. Compare against the measured base and report its difference from the historical 86/250. |
| V6. Numeric grading | Invalid commas, signed currency, leading decimals and date fragments were real problems. Bare numbers and final-line requirements are scoring choices. | Both modes use the same numeric grammar. Percentages use displayed percentage points. Legacy still accepts an unmarked last number but an invalid final marker cannot fall back to an unrelated number. Strict still requires a final answer line. |
| V7. AdamW drift | Confirmed for exactly zero gradients. Tied rewards do not imply zero gradients. | PPO, VAPO and KTO check final gradient norms. Separate critic steps are checked independently. Tests first create momentum and then supply zero gradients. |
| V8. KTO generation | Confirmed for unequal prompts or wrapped models. | Left-pad the prompt batch and unwrap the policy before generation. A single prompt does not establish padding as a cause of the old score. |
| V9 and V10. Entropy and lengths | Confirmed. Entropy was disabled in these runs. | KTO and DAPO align prediction logits with the next action. DAPO counts completion tokens for its overlong penalty. The default length threshold exceeded the benchmark limit. |
| V11. Diagnostics | Several changes improve reproducibility. | PPO masks its advantage metric. REINFORCE++ no longer requests vocabulary scores. Mixed groups are counted per prompt. The 4060 check uses groups of two and four generated tokens to keep it cheap. The actual run allows 256. The tokenizer EOS remains explicit for consistent rollout masks. |

## What the saved scores show

The saved correct-row lists let us recover paired counts. The following numbers use the latest available run for each method and the original legacy grader. A gain is a question that the base missed and the trained model solved. A loss is the reverse. These rows include different training protocols.

| Method | Gains | Losses |
|---|---:|---:|
| Dr. GRPO | 47 | 24 |
| PPO | 10 | 77 |
| VAPO | 34 | 26 |
| COPO | 2 | 82 |
| REINFORCE | 8 | 83 |
| DAPO | 43 | 27 |
| GRPO | 33 | 24 |
| GSPO | 26 | 19 |
| RLOO | 29 | 23 |
| REINFORCE++ | 25 | 25 |
| KTO | 13 | 23 |
| IPO | 25 | 42 |
| ORPO | 32 | 37 |

For Dr. GRPO the two-sided exact paired test gives 0.00855. If the family includes all 13 methods, the Bonferroni threshold at 5% is 0.00385. The 23 extra correct answers remain an observed difference for one seed. This test does not measure variation across training seeds.

## Remaining questions

- The previous PPO and REINFORCE answers averaged about seven characters. A format shortcut is plausible. Normalization can remove reward scale, and discounted advantages can favor short completions. Neither behavior alone proves a bug. The legacy bonus stays at 0.1 for continuity. The CLI accepts --format-bonus 0 to vary that one factor without changing the parser.
- COPO can reward a rejected sample through exploration. The matched run used one update and refreshed the reference each iteration, so a large ratio cannot be inferred from the score. Measure ranker accuracy on unseen training pairs and real generated answers before changing the exploration coefficient.
- Old decoded answers are unavailable. Fresh evaluations save JSONL with row IDs, answers, target numbers and re-tokenized lengths. They report both grading rules in the legacy run. The new grader and hardware can change scores, so comparisons against the original 3050 numbers cannot isolate the repetition penalty.
- The 4060 launcher checks the current Git branch before running. It does not fetch updates. The Colab algorithms notebook clones fix/trainer-audit-colab and checks the revision. No GPU launch is part of this review.
