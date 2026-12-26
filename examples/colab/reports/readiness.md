# RLHF and RLAIF training checks

The registry has 17 unique algorithms. The names `drgrpo` and `dr_grpo` select the same algorithm.
The names `reinforce++` and `reinforce_pp` also select the same algorithm.

Run `python -m pytest -o addopts= -v tests/test_training/test_algorithm_readiness.py`.
The test adds CUDA cases when PyTorch detects a GPU. Check the list of devices in the output.

The local tests used a small GPT-2 model with random initial weights. Each of the 17 registered
algorithms changed the policy weights on the CPU and on an NVIDIA RTX 3050 6 GB GPU.
The test checks for finite weights. It also checks the frozen reference when applicable.
These checks do not establish convergence, reward quality, or paper reproduction.

| Method | Test and limitations |
|---|---|
| IPO, DPO | The trainers used a chosen and a rejected answer of different lengths. IPO also ran on SmolLM2. |
| Dr.GRPO | The trainer generated answers. The SmolLM2 benchmark used a word overlap reward and a fixed generation limit. |
| GRPO, GSPO, DAPO | Each trainer generated groups of answers and used synthetic scores. |
| PPO, VAPO | The tests verified changes to both the policy and the critic. For a local reward model, supply a ThinkRL checkpoint with a trained reward head. |
| PRIME | The test verified changes to the policy and the implicit reward model. Use binary feedback and the RLOO estimator. |
| KTO | The online trainer converted scores into binary labels. |
| COPO | The test trained a reward model on a synthetic pair, saved it, reloaded it and trained the policy. Use the same vocabulary for the policy and reward model. |
| REINFORCE++ | The trainer generated multiple answers and applied a final partial gradient update. |
| STaR | The trainer generated, filtered and fine-tuned on accepted answers. The test used synthetic acceptance scores. |
| PAPO | The trainer masked prompt text. It does not implement visual occlusion. |
| REINFORCE | The trainer summed generated token log probabilities per answer. |
| ORPO | The trainer used preference pairs without a reference model. |
| RLOO | The trainer used a frozen reference and a leave-one-out baseline. |

## Equal rewards on Qwen2.5-0.5B-Instruct

Run this check from a ThinkRL installation with CUDA and the Colab dependencies.

```sh
python examples/colab/check_equal_rewards.py --output equal-rewards.json
```

The [RTX 3050 report](equal-rewards-rtx3050.json) covers all 17 trainers with rank-16 LoRA.
This is a short check of the training code. It uses four generated tokens per answer
and controlled feedback. It does not measure GSM8K accuracy.

For online groups, the first and fourth calls return mixed scores. The second returns
all zeros and the third returns all ones. Each group has four responses. The report lists
the feedback call number at each policy optimizer step in `updates`. The `gradient_max`
values are the largest absolute policy gradients after clipping at those steps.

| Methods | Observed result |
|---|---|
| DAPO, Dr.GRPO, GSPO | The policy updated on calls 1 and 4. |
| COPO | The test supplied controlled scores after training the reward head. Ties produced no pair. Updates occurred on calls 1 and 4. |
| REINFORCE | Calls 1, 3 and 4 updated the policy. A positive constant return can give a gradient without a baseline. |
| GRPO, PAPO, RLOO, REINFORCE++ | All four calls gave nonzero gradients. Reference penalties or other objectives can still contribute when external rewards match. |
| PPO, VAPO, PRIME, KTO | All four calls gave nonzero gradients. These methods also use value estimates, process rewards or binary labels. |
| STaR | The first answer and its hinted retry failed. Later answers passed. Fine-tuning started after five feedback calls. |
| DPO, IPO, ORPO | These methods used fixed preference pairs. Zero in `updates` means no scalar feedback callback was needed. |

The regression tests in `tests/test_algorithms/test_equal_rewards.py` turn off auxiliary
penalties to check that zero gradients leave both weights and AdamW step counters unchanged.

## Feedback

Human and AI feedback refer to the source of the labels or scores.
The tests used synthetic feedback and labeled HellaSwag and GSM8K data. They did not contact an external judge.

For RLOO, REINFORCE, Dr.GRPO, DAPO, GSPO, PAPO and PRIME, pass `--reward-fn path/to/reward.py` and
`--target-column answer` to the dedicated command. Use a trusted file that defines
`reward_fn(prompts, completions, targets=None)`. Return one finite number for each completion.
For PRIME, return only 0 or 1. The fallback length reward is for setup checks only.

The checks used one process, local generation, and full precision. They do not cover
distributed training, vLLM serving, quantization or mixed precision.

## Trainer commands

Use preference rows with `prompt`, `chosen` and `rejected` for ORPO. Use `prompt` and `answer` for online training.

```sh
thinkrl orpo --model MODEL --dataset pairs.jsonl --batch-size 1
thinkrl rloo --model MODEL --dataset questions.jsonl --reward-fn score.py --num-samples 4
thinkrl reinforce --model MODEL --dataset questions.jsonl --reward-fn score.py
```

The tests in `tests/test_algorithms/test_paper_objectives.py` check the following methods.

- [ORPO](https://arxiv.org/abs/2403.07691) uses the chosen answer loss and a log odds ratio from length-averaged log probabilities.
- [RLOO](https://arxiv.org/abs/2402.14740) subtracts the sampled sequence KL penalty before it calculates the leave-one-out baseline.
- [REINFORCE](https://doi.org/10.1007/BF00992696) uses the episode reward by default. The optional moving baseline uses earlier episodes.

## GSM8K pilot

Run `python examples/colab/benchmark_gsm8k.py --require-cuda --output outputs/gsm8k`
with ThinkRL and the Colab requirements installed. Use a new output path.
The [notebook](../ThinkRL_GSM8K_DrGRPO.ipynb) installs dependencies and checks the branch.

The pilot uses [Dr.GRPO](https://arxiv.org/abs/2503.20783). It subtracts the group mean
without dividing by the reward standard deviation. The loss divisor is four answers
times ten tokens. Each training question gets one group. There is no entropy bonus or KL penalty.
The verifier checks the first line of each sampled answer. Training scores the whole rollout,
up to ten tokens. Evaluation uses greedy generation and stops at the first newline.
The two shortest eligible training questions supply the examples. The script removes normalized
test question matches before it selects examples or training rows. This check cannot detect
all paraphrases or establish what the base model saw during pretraining.

The pilot uses the lm-evaluation-harness HFLM backend with a custom prompt and scorer.
Do not compare the scores directly with standard GSM8K chain-of-thought results.
