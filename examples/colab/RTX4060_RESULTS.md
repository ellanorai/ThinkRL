# RTX 4060 GSM8K results for all 17 trainers

Both runs used Qwen2.5-0.5B-Instruct, seed 42 and greedy evaluation with up to
384 generated tokens. All jobs reported finite, nonzero LoRA updates.
The primary score accepts a numeric answer. Strict grading also requires a
correct final line in the requested `#### <number>` format.

- [Original run](https://github.com/ellanorai/ThinkRL/commit/4bb3fab) used 64 training questions and 128 test questions. Base scores were 50/128 numeric and 6/128 strict.
- [Five reruns](https://github.com/ellanorai/ThinkRL/commit/a0c9839) used 256 generated preference pairs for DPO, IPO and ORPO and 128 training questions for PPO and COPO. Base scores were 103/256 numeric and 11/256 strict. The run took about 2 h 39 min including pair generation.

## Latest available score per method

Gain is the difference from the base on that run in percentage points, calculated
before rounding. The two runs have different training budgets and settings.
Use the table to compare each method with its own base. It cannot establish
a ranking across methods.

| Method | Original correct / 128 | Latest correct / total | Accuracy | Gain (pp) | Strict correct | Policy updates |
|---|---:|---:|---:|---:|---:|---:|
| copo | 35 | 103/256 | 40.23% | +0.00 | 10 | 71 |
| dapo | 50 | 50/128 | 39.06% | +0.00 | 38 | 48 |
| dpo | 3 | 103/256 | 40.23% | +0.00 | 10 | 64 |
| dr-grpo | 47 | 47/128 | 36.72% | -2.34 | 13 | 29 |
| grpo | 56 | 56/128 | 43.75% | +4.69 | 12 | 64 |
| gspo | 55 | 55/128 | 42.97% | +3.91 | 4 | 28 |
| ipo | 44 | 100/256 | 39.06% | -1.17 | 11 | 64 |
| kto | 61 | 61/128 | 47.66% | +8.59 | 18 | 64 |
| orpo | 31 | 111/256 | 43.36% | +3.13 | 19 | 64 |
| papo | 62 | 62/128 | 48.44% | +9.38 | 2 | 64 |
| ppo | 34 | 100/256 | 39.06% | -1.17 | 43 | 512 |
| prime | 59 | 59/128 | 46.09% | +7.03 | 2 | 64 |
| reinforce | 50 | 50/128 | 39.06% | +0.00 | 0 | 28 |
| reinforce-pp | 52 | 52/128 | 40.63% | +1.56 | 18 | 64 |
| rloo | 55 | 55/128 | 42.97% | +3.91 | 34 | 64 |
| star | 52 | 52/128 | 40.63% | +1.56 | 1 | 64 |
| vapo | 49 | 49/128 | 38.28% | -0.78 | 22 | 63 |

## What changed in the five reruns

The 256 test questions include all 128 from the first run. On the shared questions,
the two base runs produced identical text on 119/128 and scored 50 and 49 respectively.
The extra 128 questions are a useful separate check. They do not constitute a second seed.

| Method | Original 128 | Rerun on shared 128 | Rerun on extra 128 | Numeric wins / losses vs base on all 256 | Changed answer texts vs base |
|---|---:|---:|---:|---:|---:|
| dpo | 3 | 52 | 51 | 7 / 7 | 101 |
| ipo | 44 | 50 | 50 | 5 / 8 | 88 |
| orpo | 31 | 53 | 58 | 19 / 11 | 229 |
| ppo | 34 | 53 | 47 | 38 / 41 | 256 |
| copo | 35 | 50 | 53 | 2 / 2 | 103 |

All 3,840 decoded records, including the two base runs, reproduced the saved numeric
and strict scores. Wins and losses count changes in correctness. Two different texts
can both be correct or both be wrong.

- DPO no longer showed the previous collapse. Outputs starting with `####` fell from 125/128 to 0/256. DPO tied the base on numeric accuracy.
- ORPO had the largest numeric gain of the five, eight additional correct answers. Its two-sided exact McNemar p-value was 0.2005.
- PPO increased strict correct answers from 11 to 43, with 39 wins and 7 losses (two-sided exact McNemar p = 0.00000183). Numeric correct answers fell from 103 to 100.
- No numeric gain met the 5% threshold after Bonferroni adjustment within either run. This does not establish equivalence. The first run's DPO regression was significant.
- The second run changed code, feedback and training settings together. It cannot isolate which change caused the recovery. VAPO's normalization code changed in the second commit, but VAPO has only the earlier GPU score.
