# ThinkRL GSM8K review request

Please review the code and the experimental design before recommending more training. Return one Markdown file named GEMINI_RESPONSE.md. For each finding, give the exact file, function, evidence, consequence, smallest correction and a CPU test that fails before the correction. Separate verified bugs, benchmark design choices and hypotheses. State what remains uncertain. Do not start GPU jobs.

## Goal and source

We need to check that small language model trainers implement their intended objectives and update the right weights. We also want to compare accuracy under one small training budget. These are different questions. A passing optimizer test cannot establish a score improvement. A falling score alone cannot establish a code error.

Repository [ellanorai/ThinkRL](https://github.com/ellanorai/ThinkRL/tree/fix/trainer-audit-colab). Review the branch fix/trainer-audit-colab. The following links pin the code used for the measured results.

- [8a35447, initial twelve](https://github.com/ellanorai/ThinkRL/tree/8a35447/examples/colab). This used the local overnight queue.
- [f0f914c, four reruns](https://github.com/ellanorai/ThinkRL/commit/f0f914c). This changed sampling, critic behavior and COPO together.
- [3ad170d, matched Dr. GRPO](https://github.com/ellanorai/ThinkRL/commit/3ad170d). This removed the special Dr. GRPO sampling and dropout settings. It also changed KTO and REINFORCE++ generation.
- The subsequent 4060 handoff adds CPU tests, controlled checks, pinned weights, extra metrics and packaging. No 4060 results are included here.

## Protocol

The model was Qwen/Qwen2.5-0.5B-Instruct at 7ae557604adf67be50417f59c2c2f167def9a775. The dataset was openai/gsm8k at 740312add88f781978c0658806c59bc2815b9866. Seed 42 selected 128 training prompts and 250 test prompts. The loader excluded exact normalized question matches to the test set. It does not detect paraphrases or pretraining contamination.

The online trainers used one prompt per step, two sampled answers and up to 256 new tokens. The LoRA rank was 16, alpha 32, dropout zero and learning rate 0.00002. The benchmark set one epoch where supported. Evaluation used lm-eval 0.4.9.2 HFLM generate_until with greedy decoding, batch size four and a custom chain-of-thought prompt and grader. This is a subset experiment, not the standard full GSM8K leaderboard task. Transformers was 4.51.3, PEFT 0.13.2 and PyTorch 2.7.1+cu126. The RTX 3050 base got 86/250 (34.4%) on legacy scoring and 9/250 (3.6%) on strict scoring.

Legacy grading picks the last #### number, then a boxed number, then the last numeric value it can parse. The online reward generally equals one point for a correct numeric answer plus 0.1 for a #### number anywhere, even on an incorrect solution. KTO converts scores to binary labels at 0.5. COPO uses a learned ranker. Strict grading requires a final answer line with the marker. Switching training to strict changes both grading and reward. It is a poor way to isolate the format bonus. To isolate that bonus, retain the same numeric parser and set only the bonus coefficient to zero.

## Measured results

Every score below is a count out of 250 on the same test questions. The columns for length, format and steps refer to the most recent result in each row. Format means a recognized #### number. A dash means unavailable.

| Trainer | Original correct | Rerun correct | Mean characters | Format % | Optimizer steps |
|---|---:|---:|---:|---:|---:|
| IPO | 69 | - | 607.1 | 14 | 128 |
| ORPO | 81 | - | 249.3 | 97.6 | 128 |
| DAPO | 102 | - | 692.9 | 23.6 | 50 |
| GRPO | 95 | - | 720.0 | 58 | 128 |
| GSPO | 93 | - | 770.8 | 6 | 42 |
| RLOO | 92 | - | 735.9 | 16 | 128 |
| REINFORCE++ | 86 | - | 770.6 | 28.8 | 128 |
| KTO | 76 | - | 791.8 | 4.8 | 128 |
| REINFORCE | 52 | 11 | 7.3 | 100 | 110 |
| PPO | 5 | 19 | 7.1 | 100 | 128 |
| VAPO | 0 | 94 | 690.7 | 0 | 128 |
| COPO | 24 | 6 | 368.9 | 33.2 | 128 |
| Dr. GRPO | - | 109 | 685.8 | 71.6 | 66 |

Dr. GRPO solved 47 test items the base missed and missed 24 the base solved. It received 108 correct and 134 formatted answers in 256 training samples. It updated on 66 mixed groups. The gain was 23 answers or 9.2 percentage points. Its separate 1.5B result of 161/250 used 512 prompts and four completions. Exclude that run from this comparison.

## What we attempted and why the results are inconclusive

1. The initial smoke tests checked execution, finite gradients, tied rewards and LoRA updates. They missed an inherited generation default. Qwen supplied a repetition penalty of 1.1 when generate omitted it. The unmodified likelihood calculation did not include that transformation. This changed sampling during training. No arithmetic adjustment can recover the alternative weights. Evaluation kept the original greedy setup for both sides.
2. The first correction passed the penalty explicitly on the shared rollout path. KTO and REINFORCE++ had separate generation calls and needed a later fix. The matched target is temperature 1, top-k 0, top-p 1 and repetition penalty 1. The old six results are valid observations under the old protocol. They need replacement only for a comparison at matched sampling. IPO and ORPO trained from fixed pairs.
3. In PPO and VAPO the critic returned T-1 states. Padding on the right paired an action with a state that already included it. The last action lost its critic gradient. We aligned values on the left, located rewards by the final active action, restricted normalization to generated tokens and initialized the fresh head at zero. The small experiment omits VAPO value pretraining. With one optimizer pass over two samples in one minibatch, the initial ratio is one and clipping cannot restrain that first step.
4. PPO and REINFORCE then produced very short outputs. During training PPO had 50 correct and 184 formatted answers. At least 134 incorrect answers received a format bonus. REINFORCE had 40 correct and 177 formatted, so at least 137 incorrect answers received that bonus. The test outputs averaged about seven characters. This supports a format shortcut hypothesis. Saved aggregate scores cannot establish why it occurred. The REINFORCE padding fix affected dense rewards, while this run used a sequence reward.
5. COPO now stores a random target per visit, uses fixed features, includes the original preference pair, and applies its bonus to an unranked reference draw. The score still fell. Its reward head trains on only 128 synthetic pairs with identical reasoning and a final number shifted by one. We did not measure held-out ranker accuracy. Check whether it can distinguish correct solutions and whether the exploration gradient overwhelms the preference gradient.
6. VAPO gained eight correct answers over base but had zero recognized #### answers. Check whether the fallback parser counted incidental numbers. The trained responses from those historical runs were not retained. The handoff now scores the same new responses under both rules without a second generation pass.
7. The reruns combined changes. One seed, hardware differences, a small test set and repeated inspection limit inference. We should have tested the resolved generation configuration and gradient direction before the first long queue. Full GPU runs consumed time without isolating these causes.

## Requested review and cheapest next tests

- Inspect examples/colab/benchmark_gsm8k_lora.py, gsm8k_trainers.py and run_4060.py. Check prompt alignment, stop tokens, parser behavior, base cache keys and reward labels. Use crafted outputs with a correct number inside wrong reasoning, a wrong formatted answer, a bare number, a missing EOS and repeated markers.
- Trace thinkrl/training/grpo_trainer.py, rollout_masks.py, kto_trainer.py and reinforce_pp_trainer.py through the actual generation configuration. Compare selected token log probabilities to the sampling distribution on a tiny model. Include left and right padding, a shared EOS and pad ID, and a repetition penalty of 1.1 in the model defaults.
- Check thinkrl/algorithms and thinkrl/models/loss.py. For each method derive one hand-computed update on fixed logits and rewards. Test zero, identical positive, mixed and swapped rewards. Verify gradient sign, scale, masking, KL and optimizer momentum separately. Explain when a tied group should still update. Compare group size two with four. Check the Dr. GRPO length denominator, GRPO variance scaling, GSPO sequence ratio, DAPO filtering, RLOO baseline, REINFORCE++ normalization and KTO reference point.
- Review the earlier [PPO](https://arxiv.org/pdf/1707.06347), [VAPO](https://arxiv.org/html/2504.05118v3), [COPO](https://arxiv.org/pdf/2501.12735) and [REINFORCE](https://gwern.net/doc/reinforcement-learning/model-free/1992-williams.pdf) corrections against the original objectives. See examples/colab/paper-audit.md. Flag differences between an implementation error and a reduced training budget.
- Evaluate the ranker on held-out training pairs and check reversed pair order before more COPO training. Compare reward gradients using fixed trajectories before generating new data. For PPO inspect the critic targets and the policy ratio after the first step.
- Recommend a minimal validation plan. Use CPU tests first, then a small pilot on training-only prompts if needed. Track lengths, repeated answers, format-only rewards, valid EOS, gradient norms, KL and clipping. Keep final test data out of tuning. Identify which existing scores remain usable. Explain precisely what an additional full run would resolve.

The six-job queue is a reproducibility exercise. No one has established that running all six is necessary for debugging. The script is ready for a separate RTX 4060 machine and waits for a human launch after review.
