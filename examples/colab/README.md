# Compare ThinkRL trainers on GSM8K

See [RTX 4060 results](RTX4060_RESULTS.md) for all 17 trainers and the five reruns.
The [reports folder](reports/) contains earlier pilot results and review notes.

## RTX 4060 audit handoff

Use the prepared CUDA environment with [these dependencies](requirements.txt).
Connect AC power. Run these commands from the repository root.

```sh
git switch fix/trainer-audit-colab
git pull --ff-only
python examples/colab/run_4060_audit.py
```

Allow about four hours for planning. The previous five-method stage took
2 h 39 min including preference generation. Downloads, power limits and
the two checks below can change the total.

1. Train and reload tiny DPO, PPO and VAPO LoRA adapters. This checks hinge
   loss, gradient accumulation and local reward-model scoring.
2. Run the 17 Qwen2.5-0.5B-Instruct integration checks with 16 training
   questions and 16 test questions per method. These checks test updates.
3. If both checks pass, repeat [the five-method benchmark](run_5_algos_overnight.py)
   with seed 42. DPO, IPO and ORPO share 256 preference pairs. PPO and COPO
   use 128 training questions. Compare each method with the base on 256
   test questions. Repeated results on this split are regression comparisons.

Send the final `outputs/gsm8k-4060-audit-*.zip`. It contains the commit,
stage status, elapsed time, logs and available results. If a stage fails,
the launcher skips subsequent stages and includes the error. This run
uses local generation. It does not test vLLM or NCCL.

## RTX 4060 benchmark for all 17 trainers

The launcher checks the local branch before it imports GPU dependencies. It never switches branches or pulls updates.
Use a current checkout of `fix/trainer-audit-colab`. See [the CPU review](reports/CPU_REVIEW.md).
In the repository root, activate the prepared Python environment with CUDA PyTorch and the dependencies in
`examples/colab/requirements.txt`. Use the 4060 as CUDA device 0. The first launch needs internet access
unless the pinned Qwen model and GSM8K data are in the Hugging Face cache.

```sh
git switch fix/trainer-audit-colab
git pull --ff-only
python examples/colab/run_4060.py --benchmark
```

Each job starts with a new copy of Qwen2.5-0.5B-Instruct and a fresh rank-16 LoRA adapter.
Each trainer receives the same 64 GSM8K training questions. The benchmark compares
each trained model with the base on the same 128 test questions. The sampler excludes
the earlier 250 test questions and removes normalized question matches between splits.
The base runs once per launch on the 4060. Cache reuse requires matching evaluation settings.
Training uses seed 42, up to 256 new tokens and groups of two where applicable.
Greedy evaluation uses up to 384 new tokens to reduce incomplete answers.
This changes both the test set and the evaluation budget. Compare scores within this run only.

Allow about 12 hours as a planning estimate from earlier laptop times. Power limits,
cooling and generated answer lengths affect the duration. The live estimate updates
after each job. The launcher has no 12-hour cutoff.

Read `comparison.csv` in the ZIP. Check the status and optimizer steps first.
The primary result is `change_vs_base_pp`, the change in numeric accuracy in percentage points.
`wins` counts answers that changed from wrong to correct. `losses` counts the reverse.
`paired_p` is the two-sided exact McNemar test on those changes. `bonferroni_p`
adjusts it for all 17 comparisons. A positive change with an adjusted value below
0.05 gives stronger evidence of improvement on this sample. `strict_change_pp`
also requires the requested final answer format. One question changes accuracy by
0.78 percentage points. A single training seed cannot measure variation between runs.
Use a separate test set if you tune settings after reviewing these results.

### Short integration check

Omit `--benchmark` for the original 16-train / 16-test check with 256 tokens for both stages.

### Operation and output

Leave the terminal open. On Windows the launcher requests that the system stay awake.
Keep the machine powered and the lid open. The launcher checks the GPU, versions, rows and prompt hash.
Each method must pass a controlled update check. The queue starts with Dr. GRPO.

The legacy grader gives 2 for a correct formatted answer, 1 for other correct answers
and 0 for wrong answers. COPO uses these scores to rank candidates. KTO and STaR
threshold scores for labels or filtering. PRIME needs binary outcomes for its process
model. DPO, IPO and ORPO use fixed preference pairs. A job with no parameter
change is marked for review. Short runs can have no useful reward differences.

Send the single `outputs/gsm8k-4060-*.zip` printed at the end. It contains comparison.csv, individual score files,
decoded answers in JSONL files, the check results and logs. No model weights are saved. Failed checks skip only that method.
If the common setup fails, the ZIP contains diagnostics. A partial run returns a nonzero exit code.
Create an empty STOP file inside the new jobs directory to stop after the active job.

## Colab

Open [the LoRA notebook](./ThinkRL_GSM8K_Algorithms.ipynb) in Colab. Select a GPU and run all cells.
Change `ALGORITHM` and run the configuration cell and the following cells again.
The default `QUICK_CHECK = True` uses 8 training and 8 test questions, groups of 2 where
applicable and no checkpoint files. Check the number of optimizer steps and `weights_changed`.
A zero change can mean all responses received the same reward. An update alone cannot
establish that an algorithm improves accuracy. Set `QUICK_CHECK = False` for 512 training
questions, 250 test questions, groups of 4 and saved weights.

Each run starts from the same pretrained model. Each score archive includes the branch commit,
prompt hash, selected rows and a check for changes to the LoRA parameters.

| Names | Training data and behavior |
|---|---|
| `dr_grpo`, `grpo`, `gspo`, `dapo`, `rloo`, `reinforce`, `reinforce_pp` | The verifier scores sampled answers. REINFORCE++ uses its baseline mode. |
| `ppo`, `vapo` | The verifier scores answers. A trainable value head uses a frozen backbone. |
| `star` | One iteration filters generated solutions. A second attempt can use the training answer as a hint. Test prompts contain no hints. |
| `prime`, `kto` | PRIME trains a separate LoRA process reward model using binary feedback. KTO converts scores to labels. |
| `papo` | This tests text masking only. GSM8K has no images. |
| `dpo`, `ipo`, `orpo` | Each training solution is paired with a copy whose final number differs by one. |
| `copo` | A numeric verifier ranks generated answers and both synthetic responses against the training target. The frozen encoder supplies count features. |

The same test rows support all methods. Training costs and access to worked solutions differ.
Synthetic pairs are a basic integration check. They do not represent human preferences.
Strict scoring checks the last line for `####` and the correct number. Legacy scoring allows
a numeric fallback. Both modes default to binary rewards. Wrong answers receive zero even if they use the marker.
The optional `--format-bonus` applies only to correct, formatted responses on supported online trainers.
Use the same scoring, reward and grader versions for comparisons. See the [CPU stability investigation](reports/CPU_STABILITY.md).
The notebook uses Qwen2.5-0.5B-Instruct. Use the same settings across the runs you compare.

### Base scores

The following historical scores use grader version 1. Version 2 requires a new base evaluation.
The RTX 3050 measured the following Qwen2.5-0.5B-Instruct scores with seed 42,
a 256-token limit and an evaluation batch size of 4. See the [saved records](./baselines).

| Test size | Strict | Legacy |
|---|---:|---:|
| 8 | 2/8 (25%) | 5/8 (62.5%) |
| 250 | 9/250 (3.6%) | 86/250 (34.4%) |

The notebook defaults to legacy scoring for the quick code check. In a local Dr.GRPO run
the strict rule gave all 16 samples zero reward. Legacy mode produced four mixed groups
and changed the adapter weights. The current runner keeps sampling and dropout fixed across scoring rules.
Use strict mode for final-line verification. Only 16 of the 250 base responses had the required format.

A single greedy generation pass supplies both strict and legacy scores. The default
`BASE_MODE = "auto"` first checks the runtime cache, then the repository baselines.
A miss runs evaluation and saves both scores. The key includes the model and data revisions,
test row order, prompt hash, scoring rule, token budget, evaluation batch size, precision,
grader version, EOS token, GPU, PyTorch, Transformers and lm-eval versions. Changes to the training algorithm do not invalidate it.
The quick test questions form a subset of the full test. Test selection is independent of training size.

Scores measured on different GPUs or PyTorch builds can differ. Check `base_source` in
the score file. Use `"session"` for a baseline from the current notebook setup only.
Use `"fresh"` to repeat the base measurement and update the runtime cache.
Every training run still evaluates the trained model.

To measure both scores locally from the repository root, install the Colab requirements and ThinkRL.
Use a new output folder for each command.

```sh
python examples/colab/benchmark_gsm8k_lora.py --base-only --base-mode fresh --train-size 8 --eval-size 8 --output outputs/base-quick
python examples/colab/benchmark_gsm8k_lora.py --base-only --base-mode fresh --output outputs/base-full
```

The CLI saves the selected score in `base.json` and both scores in `outputs/base-cache`.
The repository baseline files contain evaluation settings, row numbers and metrics only.

The [local RTX 3050 pilot](reports/gsm8k-rtx3050.json) used SmolLM2-135M with a separate
[direct-answer protocol](reports/readiness.md). The base model got 2 of 100 correct. Dr.GRPO got 3 of 100.
Only 6 of 128 groups contained a mix of correct and incorrect answers.

## Test SmolLM2-135M with IPO and Dr.GRPO

Use [the GPU notebook](./ThinkRL_IPO_DrGRPO.ipynb) to load the latest commit on `fix/trainer-audit-colab`. The notebook displays the commit and checks the import path.
Select a GPU runtime in Google Colab and run all cells.

For a math test with binary rewards, use the [GSM8K notebook](./ThinkRL_GSM8K_DrGRPO.ipynb). See the [protocol and trainer checks](reports/readiness.md).

## Use local changes

From the root of ThinkRL, run `python examples/colab/build_notebook.py`.
This command puts the local ThinkRL code in the notebook. Run it again after a code change.

1. Upload `outputs/ThinkRL_IPO_DrGRPO.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select a GPU runtime.
3. Keep `algorithm = "both"` for all three scores. To test only one method against the base model, select `"ipo"` or `"dr_grpo"`.
4. Run all cells. Save the score archive. Download each checkpoint folder before the runtime stops if you need the weights.

## Test procedure

The script uses [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
to test [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) on
[HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag).

The script saves the base scores first. Each training run starts from the original model.
Each run uses the same 128 training prompts. The script excludes matching validation prompts, contexts and source IDs after normalization. It saves the selected training row numbers and the overlap counts.

- **IPO** compares the correct ending with one randomly selected incorrect ending.
  It uses one pair per batch and four batches per update.
- **Dr.GRPO** generates four endings per prompt. Each ending can have up to 16 new tokens.
  The reward is the word F1 score against the correct ending. It counts words that the two endings have in common.
  This score can reward common words even when the meaning is wrong. The script records how many groups have different rewards.

The two methods have different update counts and generation costs. This test does not control for total compute.
It uses labeled examples and a rule for feedback. There is no external AI judge.

The script reloads each checkpoint and tests the same 100 validation questions again.
It checks the row numbers and content hashes. Each evaluation uses zero example questions in the prompt.

- `base.json` contains the first scores and the validation row numbers.
- `results.json` contains the settings, scores and changes in percentage points for each completed run.
- `acc` is the fraction of correct answers.
- `acc_norm` adjusts each ending's log likelihood for length before the harness selects an answer.

One correct answer changes a score by one percentage point. Increase `eval_size` for a more precise comparison.
This test measures performance on one task after training on the same task.

## RTX 3050 results

The [score report](reports/rtx3050-results.json) contains the test settings and question hashes.
This run used the 6 GB laptop GPU and the default sample counts.

| Model | Accuracy | Length-normalized accuracy | Peak PyTorch memory during training |
|---|---:|---:|---:|
| Base | 32% | 45% | No training |
| IPO | 32% | 46% | 3,339 MiB |
| Dr.GRPO | 32% | 45% | 2,579 MiB |

The Dr.GRPO trainer used one prompt per step. The algorithm config has a separate
`batch_size` default of 64 that the trainer does not use. All 128 groups had reward variation.
The single extra correct answer for IPO on the normalized metric is insufficient evidence of a general improvement.

## Local GPU

Install the CUDA build of PyTorch for your computer. Install the dependencies in
`examples/colab/requirements.txt` and install ThinkRL with `python -m pip install -e .`.
From the root of ThinkRL, run the command below. Select an unused output directory for each run.

```sh
python examples/colab/benchmark_ipo.py --require-cuda --algorithm both --output outputs/comparison
```
