# The vLLM demo (/papers/vllm/demo): how its files are made

The page is `src/demos/vllm/` (React, six tabs). It has no model and downloads no data: the engine is
`src/demos/vllm/sim.ts`, a TypeScript copy of our from-scratch package `../minivllm/` (block manager, PagedAttention
Eq. 4, scheduler, engine loop). Every fixed number comes from the paper, from a saved run of the series
(`../results/`), or from our real vLLM run on a Colab T4 (`../../../vllm-colab/vllm_colab_results.json`).
Every other number is made live by the engine in the reader's browser.

| Script | What it makes |
|---|---|
| `export_data.py` | copies the saved numbers the page shows into `src/demos/vllm/results.json` (10 KB). It only picks and rounds; it computes nothing. |
| `make_reference.py` | runs the Python `minivllm` on fixed cases (Eq. 4 on random numbers against PyTorch, the block manager on Figures 8 and 9, the scheduler with a stub engine on three workloads and two preemption policies) and saves what it does: `results/reference.json`, `results/reference_stdout.txt`. No model is needed; a few seconds on a CPU. |
| `check_browser.mjs` | opens the page with playwright, runs the TypeScript engine on the same cases and compares it with Python, field by field. Writes `results/browser_check.txt`. |
| `make_thumb.mjs` | the card picture: the GPU memory map in the middle of a run, dark theme. Resize to 800 x 420 with `sips`. |

```bash
~/.venvs/attn/bin/python export_data.py
~/.venvs/attn/bin/python make_reference.py
node check_browser.mjs http://localhost:4190
node make_thumb.mjs http://localhost:4190 /tmp/thumb.png
sips -z 420 800 /tmp/thumb.png -s format jpeg -s formatOptions 85 --out ../../../../public/demos/vllm/thumb.jpg
```

## Where each number comes from

| Tab | Number | Source |
|---|---|---|
| 1 The KV cache | GPUs, memory for weights and KV cache, slots (15.7K, 9.7K, 60.1K) of OPT-13B, 66B, 175B | paper, Table 1 |
| 1 | 800 KB per token for OPT-13B | paper, §3; the page also works it out: 2 x 40 x 40 x 128 x 2 bytes |
| 1 | layers and heads of the OPT models | the Table 1 check of Part 5 (`../vllm_part5.py`) |
| 1 | "other data" of the OPT rows | total memory minus weights minus KV cache, from Table 1 |
| 1 | Qwen2.5-1.5B on a T4: 28 layers, 2 KV heads of 128, 28,672 bytes per token, 2.98 GB weights, 8.38 GB cache, 313,920 slots (313,823 predicted), 76 full requests | Colab run: `kv_math`, `starts[0]`. "Other data" is 85% of 15 GB minus weights minus cache |
| 1 | the growing request ("Four score and seven years ago our fathers brought forth", prompt of 7) | Figure 6 of the paper, as in `../results/part3.json` |
| 2 The waste | the memory map and its counters, "our run" bars | live: `simulateWaste` in `sim.ts`, six toy requests of `data.ts` |
| 2 | 20.4 / 13.3 / 57.3 / 8.9, 26.8 / 17.9 / 13.6 / 41.6, 38.2 / 25.2 / 36.6, 96.3 | paper, Figure 2 |
| 3 PagedAttention | block tables | live: `BlockManager` in `sim.ts`; sentences of Figures 6 and 7 |
| 3 | share of held memory that holds tokens by block size (91.1% at 16; 3.7% for chunks of 2,048), 2,000 Alpaca requests | Part 3, `../results/part3.json` (`waste`), `part3_stdout.txt` |
| 3 | Eq. 4 numbers | live: `pagedAttentionEq4` in `sim.ts`; the start values are the Background example, output (0.802, 0.599), `part3.json` (`tiny`) |
| 4 Sharing | by hand, parallel sampling, shared prefix | live: `BlockManager` |
| 4 | Figure 8 settings: 5 blocks against 8, 3 copies; beam search parents, 22 copies, 1,029 tokens copied by a contiguous cache; prefix of 41 tokens in 11 blocks | Part 4, `../results/part4.json` (`fig8`, `fig9`, `prefix`) |
| 4 | memory saved, paper: 6.09 / 8.53 / 9.79% and 37.56 / 53.13 / 55.16%; ShareGPT 16.2% to 30.5% and 44.3% to 66.3% | paper, Figure 15 and §6.3 |
| 4 | memory saved, ours | Part 4, `part4.json` (`sweep`), OPT-125M, blocks of 16 |
| 4 | prefix caching on the T4 (3.05 against 0.81 requests per second, first token 657 ms against 3,479 ms, 93.5% hit) | Colab run: `bench.prefix_on`, `bench.prefix_off` |
| 5 The scheduler | everything in the lab | live: `Scheduler` and `StubEngine` in `sim.ts` |
| 5 | Part 6 case: 138 steps, 7 preemptions | Part 6, `../results/part6.json` (`preempt`); the browser gives the same |
| 5 | the clock (8.62 ms per step and the per-sequence, per-token terms), swap times by block size, 21.1 ms to recompute, 37.7 MB cache | Part 5, `../results/part5.json` (`step`, `swap`), OPT-125M on our laptop |
| 6 The results | latency curves, capacity table, "ours" batch sizes | Part 5 simulator, `part5.json` (`curves`, `capacity`, `batch`); 15,728 slots, 1,000 requests per point |
| 6 | 7.00 / 9.81 / 13.62 / 30.42 and 7.00 / 43.24 / 72.75 / 132.44 batched requests | paper, Figure 13 |
| 6 | 1.7 to 2.7 times Orca (Oracle), 2.7 to 8 times Orca (Max), up to 22 times FasterTransformer | paper, §6.2 |
| 6 | every Colab number (60.7 to 667.9 tokens per second, 15.6 to 167.4 ms per token, capacity 5.22 requests per second, 70 preemptions with a 6,144-token cache) | Colab run: `bench.conc_*`, `bench.rate_*`, `bench.preempt_*`, `capacity_req_s`, `starts[3]` |

The paper's Figure 12 (latency against request rate on A100s) has no numbers in the text, only a plot, so the page
does not redraw it. It shows our simulator of that test and quotes the ratios of §6.2.

## Hand controls that are not in minivllm

The scheduler tab lets the reader add a request, end one, fork one (one more answer that shares every block) and take
blocks away (another job holds them). These are methods of `StubEngine` in `sim.ts` (`addRequest`, `endRequest`,
`forkRequest`, `takeBlocks`, `giveBlocks`). They call the same block manager and the same `preempt`. The fixed cases
of `check_browser.mjs` do not use them.

## Results (this machine)

- Eq. 4, 8 random cases: browser against Python Eq. 4 at most 2.2e-16; against PyTorch `scaled_dot_product_attention`
  at most 3.1e-16. Background example: the same output and denominator, difference 0.
- Block manager: Figure 8 and Figure 9 replays give the same block tables, reference counts, copies (3 and 22) and
  block counts at all 23 steps.
- Scheduler: 6 runs (Part 6 case, arrivals, several answers; recompute and swap): every field of every step equal.
  Part 6 case 138 steps and 7 preemptions; with swapping 141 steps, 6 preemptions, 17 blocks moved, at most 11 in CPU memory.
- The page plays the Part 6 case to its end with no console error. Full output: `results/browser_check.txt`.
