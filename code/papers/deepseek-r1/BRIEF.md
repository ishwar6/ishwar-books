# Brief for every writer of "DeepSeek-R1, explained" (/papers/deepseek-r1)

You write ONE page of a paper series on ishwarj.com, a long-form learning site. The series explains the paper
"DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" (arXiv 2501.12948, **version 1**,
22 Jan 2025) section by section. The reader is smart but new to the topic and must follow everything without a second
tab. Write in professional, simple English: short sentences, one idea per sentence, Feynman-style teaching. Make hard
things clear by showing them (a tiny example, a picture, real numbers), not by saying they are simple.

## Read first (required, in this order)

1. `.claude/skills/ishwar-site/SKILL.md` (hard rules), `.claude/skills/paper-breakdown/SKILL.md` (the whole method:
   PAPER boxes, page shape, equations, code two ways, screenshots, figures, mistakes table),
   `.claude/skills/site-english/SKILL.md` (sentence rules, never-say list, how to explain an equation).
2. The paper: text in `code/papers/deepseek-r1/paper_v1.txt` (page markers are 0-based; `page=` in shots is 0-based),
   PDF in `~/.cache/papers/2501.12948v1.pdf`. Read the whole paper, not only your sections, so you do not contradict
   other parts.
3. The model of style and depth: `content/papers/transformer/part-3-attention.md` and its sources in
   `code/papers/transformer/` (`part3.md`, `shots_part3.py`, `figs_part3.py`, `tx_part3.py`). Copy that shape.
4. Already on the site (link to it, never copy it): `content/writings/deepseek-4-r1-and-reasoning-by-rl.md`
   (R1 in the DeepSeek story), `content/writings/deepseek-2-the-v3-architecture.md` (DeepSeek-V3, the base model),
   `/papers/transformer/` (the Transformer).

## Two feedback rules from the site owner that matter most

- "Explain slowly. Give the background right where it is needed: the problem behind the idea, where it came from,
  and an analogy. Then a tiny worked example, a 'you are here' architecture diagram, and step-by-step pictures."
- "Write code in Python to explain everything, not just use the library, and give a second method as well."
  Every important equation or step: Method 1 our own from-scratch Python (short functions, names from the paper,
  a comment on each step, shapes in comments), Method 2 the same with a library (PyTorch, TRL, math-verify,
  transformers), then a printed check that both agree.

## Hard rules (the assembler and the owner check these)

- No em dash (U+2014) anywhere. Use a comma, a colon, brackets or two sentences.
- Never write "Claude", "ChatGPT", "lecture", "YouTube" (assembler BANNED list). Table 4 of the paper has the baseline
  "Claude-Sonnet-3.5-1022": in your prose call it "Anthropic's Sonnet 3.5". The screenshot may show the real name.
- Never invent a number. Every number is in the paper (cite the table/page) or printed by one of your scripts into
  `results/<name>_stdout.txt`. Quote output lines verbatim. If the paper does not give a value (for example GRPO's
  epsilon, beta or group size in v1), say so; you may give the value from the later long version
  (`~/.cache/papers/2501.12948.pdf`, 86 pages) or the Nature paper (`~/.cache/papers/nature-r1.pdf`,
  supplement `nature-r1-si.pdf`) and say clearly that it comes from that later version.
- PAPER boxes: title `> [!PAPER] · §2.2.1 · page 5` (printed page number). Only "**What it says:**" and
  "**What it means:**" (Feynman paragraphs). No "Context:", no "Why it matters:". A box that quotes another paper
  names it: `> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1 · page 13`. 10 to 25 boxes per part.
- Definition boxes `> [!DEFINITION] Term` at first use. End with `> [!TAKEAWAYS]` (6 to 10 facts) and
  `## The paper and the code` with ONE line of links (paper https://arxiv.org/abs/2501.12948, official repo
  https://github.com/deepseek-ai/DeepSeek-R1, our folder
  https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1).
- Opening: one or two sentences that pull the reader in. No list of what the page covers. No author section.
- Headings follow the paper with tags: `## Group Relative Policy Optimization {§2.2.1}`.
- Links between parts are relative: `[Part 2](part-2-grpo.md)`. Slugs:
  b `background-the-road-to-r1`, 1 `part-1-the-big-idea`, 2 `part-2-grpo`, 3 `part-3-rewards-and-the-template`,
  4 `part-4-r1-zero-and-the-aha-moment`, 5 `part-5-the-r1-pipeline`, 6 `part-6-distillation`,
  7 `part-7-results-failures-and-limits`, 8 `part-8-train-a-reasoner-from-scratch`.
- Length: Background 10 to 15 minutes of prose (about 2,300 to 3,500 prose words); a part 15 to 25 minutes
  (about 3,500 to 5,500 prose words, not counting code, LaTeX and alt text).
- Maths: `$$...$$` ONLY, both inline and display (the renderer ignores single `$`; check_md must report 0 single-$ signs). Explain each equation: intuition, the equation, read every
  symbol, a tiny worked example with small numbers, then real numbers from our run.

## Machine, models and the heavy-job lock

- Python: `~/.venvs/attn/bin/python` (torch 2.14 with `mps`, transformers 5, trl 1.18, math-verify, datasets,
  pymupdf). Device: `mps`, fall back to `cpu`.
- Models already on disk (use only these; the disk is nearly full, so download NO other model):
  `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (the real released R1 distill), `Qwen/Qwen2.5-Math-1.5B` (its base
  model, see §2.4), `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-0.5B`. Small datasets
  from the Hub (gsm8k, HuggingFaceH4/MATH-500) are fine. The two 1.5B models may still be downloading when you start:
  if a load fails, run `~/.venvs/attn/bin/hf download <model id>` (it resumes the same download) and continue.
- Several writers share one Mac. Every block that loads a model, generates or trains MUST run inside
  `with common.heavy('partN'):` (see `common.py`). Keep each heavy job under about 40 minutes (Part 8 training may take
  up to 90). Generate with modest limits (for example max_new_tokens 1024 to 2048, a few problems, a few samples) and
  say on the page what the limits were. Set seeds. Never time code outside the lock.
- Every script uses `common.Log(name)` so its output is saved to `results/<name>_stdout.txt`, and `common.save` for
  numbers. Terminal pictures: `python termshot.py <name>` -> `public/img/papers/deepseek-r1/<name>-run.png`.

## Files you own (only these; never edit anything else)

In `code/papers/deepseek-r1/`: `partN.md` (the page source), `shots_partN.py` (paper screenshots, names `pN-...`),
`figs_partN.py` (writes `results/figs_partN.json`), `r1_partN*.py` (experiments), `results/partN*` and
`results/r1_partN*` outputs, and `public/img/papers/deepseek-r1/pN-*` images. (For the Background, N is `b`.)
Part 8 also owns the folder `code/papers/deepseek-r1/minir1/`.
Never edit: `assemble.py`, `paper_shots.py`, `common.py`, `figlib.py`, `samfig.py`, `termshot.py`, `reader.py`,
`content/papers/deepseek-r1/index.md`, the site code in `src/`, other parts' files. If a shared tool has a bug, work
around it in your own files and tell me in your report.

## Pipeline and checks (all must pass)

```bash
cd ~/Desktop/ishwar-books/code/papers/deepseek-r1
~/.venvs/attn/bin/python shots_partN.py        # then OPEN every PNG you made and check crop and highlights
~/.venvs/attn/bin/python r1_partN.py           # experiments (inside the heavy lock)
~/.venvs/attn/bin/python figs_partN.py
~/.venvs/attn/bin/python termshot.py <log names>
~/.venvs/attn/bin/python assemble.py N --strict    # writes content/papers/deepseek-r1/<slug>.md; must pass
cd ~/Desktop/ishwar-books && node code/papers/deepseek-r1/check_md.mjs content/papers/deepseek-r1/<slug>.md  # 0 errors
grep -c $'—' content/papers/deepseek-r1/<slug>.md    # must be 0
```
Do NOT run `npm run content`, `npm run build`, git commands, or start servers. Do not commit or push.
Figures: SVG via `{{FIG:key|caption}}` with figlib/samfig, CSS classes only (no colours), aria label, full-sentence
caption. Draw a "you are here" pipeline diagram where it helps (base model -> RL -> R1-Zero; cold start -> RL ->
rejection sampling + SFT -> RL -> R1; R1 -> 800k samples -> distilled models).

## Your final report (short)

Files written; prose word count; box count; the key numbers your scripts produced (with the log file each is in);
check results (assemble --strict, check_md, em dash grep); anything you could not verify or any shared-tool bug.
