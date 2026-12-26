# CPU investigation of GSM8K training

The baseline code was edd5ade. All checks used the CPU. No policy benchmark or test-set tuning was performed.

## Can format alone change the policy?

Yes. The old reward paid 0.1 for a wrong answer containing a numeric #### marker. I used the actual PPO, VAPO and REINFORCE updates on fixed trajectories. Only the first decision was trainable. One action started a three-token wrong answer and the other started a 200-token answer. Initial probabilities were equal. The value baseline was zero. I used one epoch per update, no entropy bonus and AdamW at 0.00002.

The table shows the first loss derivative for the short answer's logit. A negative derivative increases the probability of choosing it.

| Short reward | Long reward | Previous PPO | PPO with full terminal credit | VAPO | REINFORCE |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 0 | -0.01915 | -0.02041 | 0 | -0.025 |
| 0 | 0 | 0 | 0 | 0 | 0 |
| 0.1 | 1 | -0.001153 | +0.02041 | +0.00025 | +0.225 |
| 0 | 1 | +0.000000065 | +0.02041 | +0.00025 | +0.250 |

Under the previous PPO settings, the contribution of a distant terminal reward decays by a factor of 0.99 times 0.95 per step. Removing the format bonus fixed the sign in the mixed case but left almost no gradient at the start of the long answer. The GSM8K PPO adapter now sets gamma and GAE lambda to one. This preserves the terminal reward at the first decision. It can increase variance with a learned critic. The generic PPO defaults and VAPO's separate estimators are unchanged.

All eight repeated updates in each case stayed finite. With two wrong answers and zero rewards the first decision stayed unchanged. REINFORCE favored the short wrong answer when the other answer was also wrong and received no bonus. It favored the correct answer in the mixed case. This mechanism is consistent with the historical collapse but cannot explain each old generation.

The default numeric reward now pays only for correct answers. An explicit format bonus applies only to correct formatted answers. The legacy fallback still accepts unmarked numbers. Evaluation scoring is unchanged. Reports include wrong formatted counts, per-rollout mean length, unique answer counts and mean reward where the online reward callback is used.

## Does the learned COPO reward head rank answers reliably?

I used the frozen Qwen2.5-0.5B-Instruct encoder at 7ae557604adf67be50417f59c2c2f167def9a775 in FP32. The 128 questions matched the earlier training rows. Each synthetic pair kept the original reasoning and changed the last number by one. The first 96 pairs trained each head. The remaining 32 measured ranking. Features were computed once with shared prefixes and checked against a full forward pass on the first pair. Each seed changed the head initialization and pair order. Each head used one pass, the pairwise loss, a batch of one and AdamW at 0.00001.

| Seed | Correct before / 32 | Correct after / 32 | Incorrect after / 32 |
|---:|---:|---:|---:|
| 42 | 15 | 19 | 13 |
| 43 | 14 | 24 | 8 |
| 44 | 24 | 30 | 2 |
| 45 | 28 | 32 | 0 |
| 46 | 22 | 24 | 8 |
| 47 | 28 | 28 | 4 |
| 48 | 19 | 26 | 6 |
| 49 | 30 | 31 | 1 |
| 50 | 14 | 25 | 7 |
| 51 | 12 | 16 | 16 |

Mean accuracy rose from 64.4% to 79.7%. The ten runs reuse the same 32 questions. They are not 320 independent questions. The head learned a signal, but the final result ranged from 50% to 100%. The probe cannot establish its accuracy on free-form rollouts or reproduce the exact historical head.

For GSM8K the COPO adapter now scores generated and original responses against the prompt's known training target. The verifier ranked all 32 synthetic pairs correctly in both orders under both scoring rules. It has access to the training answer by design. This is a verifier check, not a model accuracy score. The generic COPO trainer still supports learned reward models.

## Other update checks

At equal policy and reference probabilities, the old COPO settings gave a rejected draw a net loss derivative of -0.05 at unit bonus. The GSM8K adapter now uses alpha equal to beta divided by four and limits the count bonus to one. The worst derivative for that rejected draw at a unit ratio is now +0.025. Tests cover zero, one and large feature magnitudes. This bound applies at matched probabilities. The change is specific to this benchmark.

COPO now averages partial gradient groups by the actual number of contributing batches. COPO and DAPO check for zero and nonfinite gradient norms before stepping. PPO and VAPO expose policy and critic gradient norms. Compare the next run with earlier results as a changed reward and optimization protocol.

## Reproduction

From the repository root, use a CPU PyTorch environment with ThinkRL and the Colab dependencies installed. The full ranker probe needs the pinned Qwen weights and the GSM8K training split. The verifier-only option skips the encoder.

```sh
python examples/colab/cpu_stability.py
python examples/colab/cpu_ranker_probe.py --output outputs/cpu-review
python examples/colab/cpu_ranker_probe.py --output outputs/cpu-review --verify-only
python -m pytest -o addopts= -q tests/test_gsm8k_stability.py
```
