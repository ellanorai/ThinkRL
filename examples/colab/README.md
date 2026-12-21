# Test SmolLM2-135M with IPO and Dr.GRPO

Use [the GPU notebook](./ThinkRL_IPO_DrGRPO.ipynb) to load the latest commit on `fix/trainer-audit-colab`. The notebook displays the commit and checks the import path.
Select a GPU runtime in Google Colab and run all cells.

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

The [score report](./rtx3050-results.json) contains the test settings and question hashes.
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
Use [the GPU notebook](./ThinkRL_IPO_DrGRPO.ipynb) to load the latest commit on `fix/trainer-audit-colab`. The notebook displays the commit and checks the import path.
Select a GPU runtime in Google Colab and run all cells.

## Use local changes

From the root of ThinkRL, run the command below. Select an unused output directory for each run.

```sh
python examples/colab/benchmark_ipo.py --require-cuda --algorithm both --output outputs/comparison
```
