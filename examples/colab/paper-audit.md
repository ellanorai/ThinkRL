# GSM8K score review

The previous RTX 3050 run used commit 8a35447. Qwen2.5-0.5B-Instruct got 86 of 250 test questions correct (34.4%) before training. The table shows the previous scores. Each row used the same test questions.

| Method | Correct | Accuracy | Change in percentage points | Optimizer steps | Run time |
|---|---:|---:|---:|---:|---:|
| PPO | 5 | 2.0% | -32.4 | 128 | 1 h 17 min |
| VAPO | 0 | 0.0% | -34.4 | 128 | 1 h 28 min |
| COPO | 24 | 9.6% | -24.8 | 128 | 1 h 42 min |
| REINFORCE | 52 | 20.8% | -13.6 | 38 | 1 h 18 min |

## Code review

Locations refer to the corrected code. These findings explain how incorrect updates could occur. A single run cannot show how much each defect changed the score.

| Severity | Location (file:line) | Finding |
|---|---|---|
| High | thinkrl/algorithms/base.py:373 | PPO and VAPO paired an action with the state after it. The last action could not train the critic. A leading zero now aligns each action with its preceding state. |
| High | thinkrl/algorithms/base.py:358 | Counting tokens put the terminal reward in the wrong position with left padding. The code now finds the last active action. It excludes prompt and padding tokens from advantage calculation and normalization. |
| High | thinkrl/algorithms/copo.py:114 | Replay assigned a new random target to each old visit. Each visit now keeps its target. A frozen encoder supplies the features for replay and scoring. |
| High | thinkrl/models/loss.py:841 | Only the winning answer received the exploration bonus. The loss now uses the probability ratio for a reference sample selected before ranking. |
| High | thinkrl/training/grpo_trainer.py:465 | Qwen applied a repetition penalty of 1.1 during generation. The policy loss assumed unmodified probabilities. Local training now honors the generation configuration. |
| Medium | thinkrl/algorithms/reinforce.py:144 | Masked token rewards could affect earlier returns. The mask now stops the calculation. This defect did not affect sequence rewards in the old run. |

## Evidence and limits

- [PPO, equations 7 and 11-12](https://arxiv.org/pdf/1707.06347) uses a clipped policy ratio and estimates advantages from state values. Only 19 of 256 training samples were correct. With two completions in one minibatch and one epoch, the old and current policies match at the first update. Clipping cannot limit that update. This also applies to VAPO.
- [VAPO, sections 4 and 5](https://arxiv.org/html/2504.05118v3) uses separate advantage estimates for the actor and critic, asymmetric clipping, and a language model loss on positive examples. The old run started with a loss of 4.3893 at zero reward. Only 18 of 256 samples were correct. For both actor-critic runs, the new scalar head starts at zero to avoid random initial predictions. The fixed training budget excludes the paper's separate value pretraining phase.
- [COPO, Algorithm 1 and equations 16-19](https://arxiv.org/pdf/2501.12735) ranks reference samples with the original preference pair. The benchmark now includes both training answers in the ranking. It counts generated visits even on ties and retains the sampled stop token. It uses the first of two draws for the exploration estimate and the network norm divided by the square root of its output dimension for the bonus. The small reward model learns from 128 synthetic pairs. It can rank an incorrect solution first. No test solutions enter the ranker.
- [Williams, REINFORCE](https://gwern.net/doc/reinforcement-learning/model-free/1992-williams.pdf) permits a zero baseline. The default loss sums action log probabilities and applies the sequence reward. The previous run had 10 correct and 32 formatted training answers out of 256. At least 22 incorrect answers received 0.1 for format. Test format compliance increased by 22.4 percentage points while accuracy decreased by 13.6 points. This is consistent with a reward for format. It does not prove causation.

## Repeat the comparison

Use the same 128 training questions, 250 test questions, seed 42, two completions, 256-token limit, evaluation batch size 4, one epoch, learning rate 0.00002, LoRA rank 16 and alpha 32. Keep legacy scoring and the matching cached base score. The sampling corrections, critic initialization and COPO ranking change training behavior. The run tests these changes together. It cannot isolate their effects or reproduce the full paper experiments.

Run from the repository root in the CUDA environment. The runner creates a separate output folder and continues after a failed job.

```sh
python examples/colab/run_overnight.py --skip ipo orpo dapo grpo gspo rloo reinforce_pp kto dr_grpo papo prime star dpo
```

Use summary.csv for the scores. Check each results.json for row IDs, model, seed and score settings before comparing runs. Use progress.log for the current job and its time estimate.
