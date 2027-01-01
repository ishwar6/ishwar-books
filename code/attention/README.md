# Attention, From the Ground Up (code)

Code and results for the series at https://ishwarj.com/writings/attention-1-self-attention/

The series has 35 short pages and 3 pages for revision. They come from eight source files: 1 the idea, 5 position, 2 store less, 3 look at fewer words, 4 fixed memory, 6 the maths, 7 the lists of equations, 8 revision.

| File | What it does |
|---|---|
| `part1_attention.py` | Source 1: self-attention by hand, the √d scaling experiment, multi-head attention checked against PyTorch, real attention maps from Qwen2.5-0.5B |
| `part1_coref_check.py` | Source 1: tests the pronoun head on six unseen sentences |
| `part2_kv_variants.py` | Source 2: GQA/MQA checked against PyTorch, Qwen2.5-0.5B layer 0 recomputed by hand, decode timing for 32/8/1 KV heads, MLA (full and absorbed paths), KV cache sizes of real models |
| `part3_sparse.py` | Source 3: sliding-window attention checks, receptive field via gradients, rolling buffer cache, KV memory for Gemma 3 / Mistral / gpt-oss, decode timing |
| `part3_qwen.py` | Source 3: Qwen2.5-0.5B with windows and attention sinks; a DeepSeek-style lightning indexer per layer, trained with the dense warm-up KL loss and tested with top-k sparse attention |
| `part4_linear.py` | Source 4: linear attention (parallel vs recurrent), overwrite and capacity tests for the delta rule, forget-gate fading, our gated delta rule vs the Qwen3-Next reference code, hybrid memory, decode timing |
| `part4_train.py` | Source 4: five small models (softmax, gated, linear, Gated DeltaNet, hybrid) trained on books and on an associative-recall task |
| `part1_masks.py` | Source 1: shuffled words, the kinds of mask, and why one pass trains every position |
| `part1_heads.py` | Source 1: induction heads, found with repeated random tokens and then switched off; scores with and without QK normalisation |
| `part1_flash.py` | Source 1: softmax in blocks, and PyTorch's attention against the written-out one (time and memory) |
| `part1_cross.py` | Source 1: cross-attention, the scores of Luong et al., and the alignment of a small translation model |
| `part2_round_cache.py` | Source 2: the KV cache of Qwen2.5-0.5B in 8, 4 and 2 bits |
| `part2_forget.py` | Source 2: three quarters of the cache thrown away by different rules |
| `part2_uptrain.py` | Source 2: GPT-2 from 12 key/value pairs to 3, started in three ways |
| `part2_counts.py`, `part3_costs.py` | Sources 2 and 3: sums from published config files |
| `part3_sinks.py`, `part3_first.py` | Source 3: the first token as a place to rest, and what happens when a window cuts it off |
| `part3_family.py` | Source 3: the reach of windows with gaps and shifts, and eight rules for which tokens to read |
| `part4_parallel.py` | Source 4: the delta rule and its gated form for a whole text at once |
| `part4_ssm.py` | Source 4: S4, Mamba, Mamba-2, TTT and Performer checked on small numbers |
| `part4_models.py` | Source 4: what open models use, from their config files |
| `part4_fastgdn.py`, `part4_gdn_time.py`, `part4_gdn_train.py` | Source 4: Gated DeltaNet trained with a triangular solve instead of a loop |
| `part5_position.py`, `part5_rope.py` | Source 5: the examples by hand, GPT-2's position vectors, and RoPE checked against Qwen2.5-0.5B |
| `part5_tiny.py`, `part5_long.py` | Source 5: five tiny models with different positions, and a real model read far beyond its length |
| `part6_check.py`, `part6_lowrank.py` | Source 6: every equation and worked number of the maths pages, and how many numbers a token needs |
| `partN.md`, `assemble.py`, `build.sh` | one source file holds several pages; `STRICT=--strict bash code/attention/build.sh` (from the repo root) writes them all and refuses a page over 15 minutes |
| `equations.py` | collects the marked equations of all pages into the two lists (`part7.md`) |
| `sketches_pN.mjs` | the hand-drawn sketches |
| `maps_pN.json`, `map_all.json`, `maps.mjs` | the words of the mind maps (one for each page, one for the whole section) and the program that draws them |
| `cards_pN.json`, `cards.mjs` | the revision cards |
| `part6_labs_check.mjs` | checks the sums behind the simulators of the maths pages |
| `paper_shots.py`, `shots_pN.py` | cuts highlighted excerpts (text, equations, figures, tables) out of the research papers' PDFs for the "From the paper" boxes: `python paper_shots.py 1 2 3 4` |
| `figlib.py`, `figs_part*.py` | draws the figures from the results |
| `results/` | the JSON every number in the articles comes from |

```bash
pip install torch transformers
python part1_attention.py
python part1_coref_check.py
python part2_kv_variants.py
python part3_sparse.py
python part3_qwen.py
python part4_linear.py
python part4_train.py
```
