# Brief for every writer of "DeepSeek, From the Ground Up"

You write ONE part of an 8-part writing series on ishwarj.com, a long-form learning site. The reader is smart but
new to the topic and must follow everything without a second tab. The model of good writing is Richard Feynman
teaching students: make hard things feel clear by showing them, not by saying they are simple.

## Read first (required)

1. `.claude/skills/site-writing/SKILL.md`, `.claude/skills/site-english/SKILL.md` (sentence rules, never-say list,
   equations), and sections 2, 4, 6, 7 of `.claude/skills/paper-breakdown/SKILL.md` (paper boxes, equations,
   screenshots, figures).
2. The research dossiers in `code/deepseek/research/` (01 catalog/openness, 02 architecture, 03 training/RL,
   04 hardware/serving, 05 specialised models). They hold every sourced fact, number, PDF page and exact quote.
   **Use only numbers that appear there or in a primary source you open yourself.** If the dossier says UNVERIFIED,
   either verify it from the primary source or say clearly in the text that it is not confirmed.
3. A model part for the style and depth: `content/writings/llm-inference-3-vllm.md` and
   `content/writings/attention-2-mqa-gqa-mla.md`.

## The series (link between parts with relative links like `[Part 2](deepseek-2-the-v3-architecture.md)`)

| Part | File slug | Scope |
|---|---|---|
| 1 | deepseek-1-every-model-and-what-is-open | The lab, every model 2023 to Nov 2026 with sizes/context/license, what is open (weights, inference code, training code, data, infra libraries), API |
| 2 | deepseek-2-the-v3-architecture | DeepSeekMoE, MLA, aux-loss-free balancing, node-limited routing, MTP, configs, the 671B/37B breakdown |
| 3 | deepseek-3-training-v3 | Pre-training V3: data, FP8, DualPipe, cluster, Fire-Flyer, cost and what it excludes |
| 4 | deepseek-4-r1-and-reasoning-by-rl | GRPO, R1-Zero, the R1 pipeline, distills, Nature version and $294K, V3.1 hybrid thinking, V3.2 RL, V4 on-policy distillation |
| 5 | deepseek-5-sparse-attention-and-v3-2 | NSA, DSA (lightning indexer, top-k), V3.2-Exp and V3.2, cost curves, kernels |
| 6 | deepseek-6-v4-and-v4-1 | V4 (CSA/HCA hybrid attention, mHC, FP4, 1M context, DSpark), V4.1 (causal encoder-decoder, Engram), KV per token across generations |
| 7 | deepseek-7-running-deepseek | Memory arithmetic, GPUs/CPU/RAM needed, quantized files, llama.cpp/KTransformers/vLLM/SGLang, DeepSeek's own serving system, open infra |
| 8 | deepseek-8-the-specialised-models | Coder, Coder-V2, Math, Math-V2, Prover, VL/VL2, Janus, OCR/OCR 2, ESFT, GRM |

Existing site pages to link instead of repeating: `attention-2-mqa-gqa-mla.md` (MLA basics),
`attention-3-sliding-window-sparse.md` (sparse attention), `llm-inference-2-kv-cache.md`, `llm-inference-3-vllm.md`,
`llm-inference-4-speculative-decoding.md`, `llm-inference-7-beyond-one-gpu.md` (expert parallelism),
`how-models-are-trained-today.md`. Link them; do not copy them.

## Files you own (only these; never edit anything else)

In `code/deepseek/`: `partN.md` (the source), `figs_partN.py` (writes `results/figs_partN.json`),
`shots_partN.py` (paper screenshots), `partN_*.py` (experiments), `results/partN*` (outputs).
Images: `public/img/deepseek/papers/pN-*.png` and `public/img/deepseek/pN-*.png`.
Shared and read-only for you: `paper_shots.py` (import `shot`), `figlib.py`, `common.py` (`Log`, `save`),
`termshot.py`, `assemble.py`, the research dossiers. **Do not edit content/, src/, scripts/, other parts, the
shared files, or run npm.** Do not commit or push. Do not start servers.

## Frontmatter of partN.md

```yaml
---
title: "..."            # clear, specific, no colon chains
description: "..."      # under ~155 characters, no undefined jargon
date: 2026-11-10
tags: [deepseek, ...]
series: "DeepSeek, From the Ground Up"
series_part: N
motif: graph | code | grid | waves | timeline | kv | blocks
accent: "#hex"
---
```

## Shape of a part

1. Hook: a concrete scene or one striking sourced number, then why it matters. Then
   `> [!TIP] The whole idea in one minute`.
2. Sections that go idea -> mechanism -> numbers -> limits, built from zero. Background at the moment it is needed:
   the problem that forced the idea, an analogy, a tiny worked example, then the real thing.
3. `> [!DEFINITION] Term` box for every technical term at first use. Never use a term before it is defined.
4. Paper boxes (several per part, real highlighted screenshots of internal pages, not just page 1):
   ```markdown
   > [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §2.1.2 · page 8
   > [![Alt text describing exactly what the crop shows](/img/deepseek/papers/p2-aux-loss-free.png)](/img/deepseek/papers/p2-aux-loss-free.png)
   >
   > **What it says:** short quote or close paraphrase with the key phrase "in quotes".
   >
   > **What it means:**
   >
   > Feynman-style paragraphs: analogy or tiny example, what the authors mean but do not write, the consequence.
   ```
   No "Context:" line, no "Why it matters:" line. Make the crops with `shots_partN.py`
   (`from paper_shots import shot`; `shot(name='p2-...', arxiv_id='2412.19437', page=<0-based>, anchor='...',
   highlight=['...'], ...)`), then OPEN every PNG with the Read tool and check the crop and highlights.
5. Equations per site-english: intuition, `$$...$$`, every symbol in words, a tiny worked example with numbers the
   reader can check, then the real numbers with their source. Use `$$` for inline and display maths (never single `$`).
6. Figures: SVG via `{{FIG:key|full-sentence caption}}`, drawn in `figs_partN.py` with figlib, CSS classes only
   (`box`, `box-1`, `box-2`, `box-on`, `s1..s3`, `l1..l3`, `t-title`, `t-note`, `t-tick`, `t-muted`, `axis`, `grid`,
   `edge`, `arrow`), never colours. Readable at phone width (font sizes come from the classes). 6 to 14 per part.
7. Real code where it teaches (memory arithmetic, a toy MLA compression, GRPO advantages on a toy group, a top-k
   indexer on random data, parameter counts from the real config.json files). Scripts use `common.Log` so output is
   saved to `results/<name>_stdout.txt`; show code and its real output verbatim. Run with `~/.venvs/attn/bin/python`
   (torch, transformers 5.18, pymupdf). The real `config.json` of DeepSeek-V2-Lite-Chat is in
   `~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V2-Lite-Chat/snapshots/*/` and `transformers` has native
   `DeepseekV2Config`/`DeepseekV2ForCausalLM`; you may build tiny random-weight versions to show shapes. Do not
   download large weights. Keep experiments CPU-light (another process is using the GPU).
8. `> [!TIP] In production` and `> [!WARNING]` where useful; tables for comparisons; deep extras in
   `<details><summary>Research notes: ...</summary> ... </details>`.
9. End: `> [!TAKEAWAYS]` (6 to 10 facts), a "Next" paragraph linking the next part, and a short `## References`
   (papers with arXiv links, official repos and docs actually used). Check every link with
   `curl -s -o /dev/null -w '%{http_code}' -L <url>`; 404 is not acceptable (403 from bot-blocking sites is OK).

Length: 5,000 to 8,000 words of prose (not counting SVG). Every section must teach.

## English rules (hard)

- Sentences at most 25 words, paragraphs at most 6 sentences, active voice, one word one meaning.
- Approved words: use/get/show/help/start/about/enough/more/make sure/to/before/because of. Never utilize, obtain,
  demonstrate, facilitate, commence, approximately, sufficient, additional, ensure, in order to, prior to, due to.
- **Never the em dash character (U+2014).** Use a comma, colon, brackets or two sentences.
- Never write: "in plain English", "in simple words", "simply put", "Let's dive in", "for beginners", "easy",
  ChatGPT, Claude, any course/lecture/YouTube name. No meta preamble ("In this part we will..."). No author bios.
- Be exact; keep what a source says apart from your own reading; label estimates as estimates and third-party
  claims as third-party. Say which paper version a number comes from when versions differ.

## Checks before you report (all must pass)

```bash
cd ~/Desktop/ishwar-books/code/deepseek
~/.venvs/attn/bin/python shots_partN.py && ~/.venvs/attn/bin/python figs_partN.py
~/.venvs/attn/bin/python assemble.py N --strict          # 0 STE problems, writes content/writings/<slug>.md
cd ~/Desktop/ishwar-books && node code/papers/sam/check_md.mjs content/writings/<slug>.md   # 0 KaTeX errors
grep -n $'\u2014' code/deepseek/partN.md                  # nothing
```

## Final report (under 300 words)

Files written; word count; number of paper boxes, figures, definitions; the key numbers used and their sources;
check results (STE, KaTeX, links); anything you could not verify or left out.
