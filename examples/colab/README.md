# Compare SmolLM2-135M before and after IPO

From the root of the ThinkRL checkout, run `python examples/colab/build_notebook.py`.
The notebook includes the local source files. Build it again after you change the code.

1. Upload `outputs/ThinkRL_IPO.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select a GPU runtime. Run all cells.
3. Save the score archive. To keep the trained model, download the checkpoint folder before the runtime stops.

The script uses [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
to test [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) on
[HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag).
It saves the base scores before it trains the model.

ThinkRL IPO uses 128 pairs from the training split. Each pair has one correct ending
and one randomly selected incorrect ending. The script excludes prompts in the validation split.
It updates the full model for one epoch. It uses one pair per batch and four batches per update.

The script reloads the checkpoint. It tests the same 100 validation questions again.
It checks the row numbers and the content hashes. Neither test gives the model examples in the prompt.

- `base.json` contains the first scores and the validation row numbers.
- `results.json` contains both scores, the change in percentage points, and the run settings.
- `acc` measures the fraction of correct answers.
- `acc_norm` adjusts each ending's log likelihood for its length before it selects an answer.

Use the small run to check the procedure. A change of one correct answer moves the score by one percentage point.
Increase `eval_size` for a more precise comparison. This test measures performance on one task after training on that task.
