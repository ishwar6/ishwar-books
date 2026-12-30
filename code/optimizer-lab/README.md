# Racing AdamW on a laptop: experiment code

Source for [Racing AdamW on a Laptop: A Research Log](https://ishwarj.com/writings/racing-adamw-on-a-laptop).
Edit `article.md`, then run `figures.py` and `assemble.py`; the published Markdown is generated from this source plus saved SVGs.

## What was run

Everything ran on one Apple M5 Pro laptop (64 GB), Python 3.12, PyTorch 2.16 on the Apple GPU (`mps`), 32-bit floats.
Data: TinyStories, training shard 0 of 4, remapped to a vocabulary of 8,192 word pieces. Target: validation loss 2.09.

- `prepare_data.py`: downloads the data, removes validation stories that also appear in training, and writes token files.
- `model.py`: a GPT-2 style Transformer with tied embeddings.
- `optimizers.py`: AdamW groups, Muon with Newton-Schulz orthogonalization, row norm, the weight average, and the input-statistics step.
- `train.py`: one training run. It logs validation loss of the raw and averaged weights on a fixed set of 2,560 windows.
- `paired.py`, `compare_pairs.py`: two runs in one process, taking turns, and the ratio of their time and tokens to the target.
- `analyze.py`: tokens and seconds to a target loss for every run in `runs/`.
- `profile_step.py`: time of the forward and backward pass and of the optimizer step, measured apart.
- `export_results.py`, `figures.py`, `assemble.py`: build the article's curves, figures and Markdown.

`results/summary.json` holds the numbers the article quotes, typed from the experiment journal. `results/curves.json` is exported from the run logs.
Timings come from a laptop that was also in use, so every time claim in the article uses paired runs that take turns.
