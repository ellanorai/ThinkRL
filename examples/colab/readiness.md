# RLHF and RLAIF training checks

The registry has 17 unique algorithms. The names `drgrpo` and `dr_grpo` select the same algorithm.
The names `reinforce++` and `reinforce_pp` also select the same algorithm.

Run `python -m pytest -o addopts= -v tests/test_training/test_algorithm_readiness.py`.
The test adds CUDA cases when PyTorch detects a GPU. Check the list of devices in the output.

The local tests used a small GPT-2 model with random initial weights. Each of the 15 implemented
algorithms changed the policy weights on the CPU and on an NVIDIA RTX 3050 6 GB GPU.
The test checks for finite weights. It also checks the frozen reference when applicable.
These checks do not establish convergence, reward quality, or paper reproduction.

| Method | Test and limitations |
|---|---|
| IPO, DPO | The trainers used a chosen and a rejected answer of different lengths. IPO also ran on SmolLM2. |
| Dr.GRPO | The trainer generated answers. The SmolLM2 benchmark used a word overlap reward and a fixed generation limit. |
| GRPO, GSPO, DAPO | Each trainer generated groups of answers and used synthetic scores. |
| PPO, VAPO | The tests verified changes to both the policy and the critic. For a local reward model, supply a ThinkRL checkpoint with a trained reward head. |
| PRIME | The test verified changes to the policy and the implicit reward model. Use binary feedback and the RLOO estimator. The standalone RLOO algorithm is incomplete. |
| KTO | The online trainer converted scores into binary labels. |
| COPO | The test trained a reward model on a synthetic pair, saved it, reloaded it and trained the policy. Use the same vocabulary for the policy and reward model. |
| REINFORCE++ | The trainer generated multiple answers and applied a final partial gradient update. |
| STaR | The trainer generated, filtered and fine-tuned on accepted answers. The test used synthetic acceptance scores. |
| PAPO | The trainer masked prompt text. It does not implement visual occlusion. |
| REINFORCE | Only the algorithm training step ran. There is no separate trainer or CLI. |
| ORPO, RLOO | Both constructors raise `NotImplementedError`. |

## Feedback

Human and AI feedback refer to the source of the labels or scores.
The tests used synthetic feedback and labeled HellaSwag data. They did not contact an external judge.

For Dr.GRPO, DAPO, GSPO, PAPO and PRIME, pass `--reward-fn path/to/reward.py` and
`--target-column answer` to the dedicated command. Use a trusted file that defines
`reward_fn(prompts, completions, targets=None)`. Return one finite number for each completion.
For PRIME, return only 0 or 1. The fallback length reward is for setup checks only.

The checks used one process, local generation, and full precision. They do not cover
distributed training, vLLM serving, quantization or mixed precision.
