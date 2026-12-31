# The DeepSeek-R1 demo (/papers/deepseek-r1/demo): how its files are made

The page is `src/demos/deepseek-r1/` (React, seven tabs; the first, "The idea", is for a reader who has not read the paper and
shows one round of GRPO as a three.js scene, `src/three/r1/roundScene.ts`, drawn from the real groups of `grpo.json`). Every number it shows comes from the paper
(`../paper_v1.txt`, the text of arXiv 2501.12948v1) or from a saved result of the series (`../results/`), through the
files in `public/demos/deepseek-r1/` that the scripts here make. The reward rules and the GRPO maths run in the
reader's browser: `src/demos/deepseek-r1/r1Math.ts` is a port of `../minir1/template.py`, `rewards.py` and `grpo.py`.

| Script | What it makes |
|---|---|
| `export_paper.py` | `paper.json`: Tables 2, 4, 5 and 6 and the quoted phrases of tab 1. Each number and phrase is checked on its page of `../paper_v1.txt`; the script stops if one is missing (160 numbers and phrases). |
| `export_run.py` | `run.json` (tab 4): both Part 8 training logs (`r1_part8_log_{instruct,base}.jsonl`, every step), the saved groups (`r1_part8_samples_*.json`), the held-out evaluation (`r1_part8_eval_*.json`). `think.json` (tab 5): Part 4's 320 answers (`r1_part4_gen_*.jsonl`) graded with `../r1_part4_analyze.py`, the summary of `r1_part4.json`, the text of samples 1 to 3. `rewards.json` (tab 2): six real answers of the Part 8 samples. Asserts that our rules give the logged rewards again and that the totals equal `r1_part4_stdout.txt` (101 and 61 right). One long dash in one saved answer is written as ` - `. |
| `grpo_step.py` | `grpo.json` (tab 3): for the six saved groups of the Instruct run, the log-probability of every answer token with Qwen2.5-0.5B-Instruct before and after one real GRPO update on that group (`minir1.grpo.grpo_loss`, eps 0.2, beta 0.04, AdamW), for two learning rates. Log: `results/grpo_step_stdout.txt`. |
| `make_reference.py` | `results/reference.json`: what Python says for 155 completions (rewards), 7 prompts, 222 GRPO settings, 141 pass@k values and 6 votes. |
| `check_browser.mjs` | opens the page with playwright, types the completions and moves the controls, and compares the page with `reference.json`. Writes `results/browser_check.txt`. |
| `make_thumb.mjs` | the card picture `thumb.jpg` (the pipeline diagram, dark theme, 800 x 420). |

```bash
python3 export_paper.py                       # no model, under a second
~/.venvs/attn/bin/python export_run.py        # no model, a few seconds (needs math_verify)
~/.venvs/attn/bin/python grpo_step.py         # Qwen2.5-0.5B-Instruct on a CPU, float32: 162 s on this machine
~/.venvs/attn/bin/python make_reference.py    # a few seconds
node check_browser.mjs http://localhost:4190
node make_thumb.mjs http://localhost:4190 /tmp/thumb.png && sips -z 420 800 -s format jpeg /tmp/thumb.png --out ../../../../public/demos/deepseek-r1/thumb.jpg
```

## Where each number on the page comes from

| Tab | Number | Source |
|---|---|---|
| 1 The pipeline | Tables 2, 4, 5, 6; 15.6% to 71.0%; 86.7%; 600k, 200k, 800k; 671B and 37B; the quotes | `paper.json`, checked by `export_paper.py` on pages 5 to 15 |
| 1 | language reward 6 of 11 words = 0.545 | `../results/r1_part5_lang_stdout.txt`, case B |
| 1 | rejection sampling 80, 42, 41, 39 | `../results/r1_part5_reject.json` (`funnel`) |
| 1, 6 | our distillation test: 0.484 (31/64) and 0.328 (21/64), 33 of 64 cut, 31 of 31 finished answers right | `../results/part6_regrade.json` and `part6_regrade_stdout.txt` |
| 2 The reward rules | every 0, 1 and parsed value | computed in the browser by `r1Math.ts`; real answers from `rewards.json` |
| 3 One GRPO step | rewards, mean, std, advantages, ratios, clipped share, KL, loss | computed in the browser from `grpo.json`; gradient norm and "Python's loss" from `grpo.json` (`updates`) |
| 4 A real training run | every curve, the step values, 10-step means and window means | `run.json` (the Part 8 logs); means computed in the page from the logged steps |
| 4 | held-out 16.5% to 39.0% (Instruct), 10.0% to 4.0% (base), format and length | `../results/r1_part8_eval_*.json` |
| 5 Thinking longer | lengths, histogram, reflection words, pass@1, the grid, 609/785 and 1605/2048 tokens | `think.json` (from `../results/r1_part4.json` and the saved answers) |
| 5 | Figure 3 and Table 3 of the paper | the series screenshots `public/img/papers/deepseek-r1/p4-figure3.png`, `p4-table3.png`; page numbers and 15.6%, 71.0% from the paper |
| 5 | answers of 115 to 160 tokens in our run | `../results/r1_part8_eval_instruct.json` (115.1, 159.8) |
| 6 Results | pass@1, cons@k, pass@k | computed in the browser (`r1Math.ts`, a port of `../r1_part7_passk.py`); the four vote cases are that script's |
| 6 | the paper's tables; temperature 0.6, top-p 0.95, 4 to 64 samples, 32,768 tokens | `paper.json`; page 12 of the paper |

The table rows of one model are named "Sonnet 3.5 (Anthropic)", as in Part 6 of the series.

## Results (this machine)

- `check_browser.mjs` (`results/browser_check.txt`): the rewards, the total and the parsed value equal Python's on
  155 of 155 completions typed into the page (2 of them are cases where Python raises an error and the page shows
  "error"); the prompt equals `template.py` on 7 of 7 questions.
- GRPO, 222 settings set with the page's controls: max advantage difference 8.5e-8; the clipped share counts the same
  tokens (difference 0); mean KL within 6.6e-6 relative; the loss within float32 rounding (the page uses float64,
  PyTorch float32; see the file for the exact figures).
- pass@k: 141 values within 2.2e-16 of `math.comb`; cons@k: 6 of 6 cases with both tie rules.
- `grpo_step.py`: with learning rate 1e-7 the ratios of the step-100 group stay between 0.66 and 1.20 and 0.38% of
  the tokens are clipped; with 3e-6 (our run's rate) they reach 0.0018 to 38.9 and 24.4% are clipped. The update and
  the ratios use the same 8 answers, so the ratios move more than in the real run.

## What the demo cannot show

- We did not save the weights of later training steps, so the old policy of every group in tab 3 is the starting
  model, not the model of that step.
- Tab 5 shows a distilled model's long answers, not R1-Zero's growth during RL: that run needs a cluster.
- Only samples 1 to 3 of each problem have their text in `think.json` (to keep the page small); the other five have
  their numbers only.
