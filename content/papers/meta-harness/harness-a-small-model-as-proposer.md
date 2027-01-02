---
title: "A Small Model Writes the Harness"
description: "Now a language model reads the folder and writes the code. Half of its proposals crash or repeat old ones, and its best idea is a bug. What that says about the method, and what it does not."
part: 6.3
covers: "§1, §3, Appendices A.1 and D"
date: 2026-10-18
tags: [meta-harness, harness-engineering, from-scratch, python, llm, agents]
---

Ask a small language model to improve a program. It returns a file that imports a function that does not exist. On the next try the file runs, and the score goes up. Then you read the code and find a mistake in the part that chooses the examples.

Meta-Harness needs a **proposer**: a model that reads earlier attempts and writes new code around a frozen model. The paper uses a strong coding agent. This page puts a small local model in that place, inside [our laptop loop](part-6-build-it-from-scratch.md), and asks how much depends on the proposer.

The task is the same as in [the search with fixed rules](harness-the-scripted-search.md): label bank messages with one of 10 intents. The rules reached 58.0% on the search set from a best seed of 42.0%.

## Proposer 2: a small local model {§1}

Now the real idea of the paper: a language model reads the folder and writes the code. We use a model that fits next to the task model on a laptop: Qwen2.5-1.5B-Instruct.

> [!PAPER] · Appendix D
> [![Appendix D: write a good skill; the skill text is the primary interface for steering the search, and it should constrain outputs and safety-relevant behavior, not the proposer's diagnosis procedure](/img/papers/meta-harness/p6-skill.png)](/img/papers/meta-harness/p6-skill.png)
>
> **What it says:** the skill text is "the primary interface for steering the search". It should "constrain outputs and safety-relevant behavior, not the proposer's diagnosis procedure". The authors tune it with a few short runs of 3 to 5 iterations.
>
> **What it means:**
>
> A skill is a short instruction sheet for the agent: your job, where the files are, what you may not touch, what to hand in. It does not say how to think. The paper's advice is to say what to deliver and leave the diagnosis to the agent.
>
> That advice assumes an agent that can diagnose. We follow it anyway, and see what happens when the agent is small.

> [!DEFINITION] Skill
> A text file of instructions that an agent reads before it starts work. Ours is `skill.md`. It gives the harness interface, the folder layout and the rules (no files, no network). It also fixes the output: one `IDEA:` line, then the whole file.

`LocalLLMProposer` works in two steps per proposal. First, it sees the list of candidates and names up to 3 files it wants to read. Second, it gets shortened copies of those files and writes a complete harness. We also always show it the source of the best harness, with the instruction to start from it. Without that help, both proposals of a first test crashed: one used a class that did not exist, and the other imported a made-up module. If its file fails validation, it gets the error and one more try.

```text
run local-llm-1: proposer local-llm, 5 iterations x 2 proposals
task model Qwen/Qwen2.5-0.5B-Instruct on mps; 10 labels; memory 60, search 50, test 100 (test is never shown to the proposer)
== seeds (3)
  + 000_zero_shot                                search acc  32.0%   ctx   402 chars   calls 1.0   (75.6s)
  + 001_few_shot_8                               search acc  42.0%   ctx  1139 chars   calls 1.0   (68.2s)
  + 002_few_shot_all                             search acc  26.0%   ctx  5803 chars   calls 1.0   (79.1s)
== iteration 1: 2 proposals (413s to propose)
  x 003_llm_t1_0                                 rejected: ImportError: cannot import name 'log' from 'hlib' (.../scratch/hlib.py)
  + 004_llm_t1_1                                 search acc  48.0%   ctx  1848 chars   calls 1.0   (40.7s)
== iteration 2: 2 proposals (237s to propose)
  + 005_llm_t2_0                                 search acc  36.0%   ctx  1870 chars   calls 1.0   (36.9s)
  + 006_llm_t2_1                                 search acc  48.0%   ctx  1848 chars   calls 1.0   (31.9s)
== iteration 3: 2 proposals (376s to propose)
  x 007_llm_t3_0                                 rejected: duplicate: same code as 004_llm_t1_1
  x 008_llm_t3_1                                 rejected: duplicate: same code as 004_llm_t1_1
== iteration 4: 2 proposals (239s to propose)
  x 009_llm_t4_0                                 rejected: NameError: name 'aspect' is not defined | draft = parse_label(self.llm(self.prompt(text, s
  + 010_llm_t4_1                                 search acc  48.0%   ctx  1848 chars   calls 1.0   (12.9s)
== iteration 5: 2 proposals (111s to propose)
  x 011_llm_t5_0                                 rejected: duplicate: same code as 005_llm_t2_0
  + 012_llm_t5_1                                 search acc  48.0%   ctx  1848 chars   calls 1.0   (8.6s)
== search done in 29.8 min: {'proposed': 10, 'rejected': 5, 'duplicates': 3, 'evaluated': 5}
```

Of 10 proposals, 2 crashed validation, 3 were exact copies of earlier code, and 5 ran. The best search score is 48.0%, 6 points above the best seed and 10 points below the scripted proposer. But the score does not tell the whole story. The files do.

<figure class="fig sketch"><svg viewBox="0 0 600 250" role="img" aria-label="Ten proposals: five ran, three were copies, two crashed."><path class="sk-f3" d="M20 60L62 60Q66 60 66 64L66 120Q66 124 62 124L20 124Q16 124 16 120L16 64Q16 60 20 60Z"/><path class="sk-l3" d="M17.8 58.6 C30.3 60.5, 36.9 60.2, 60.3 58.6 M19.4 59.8 C33.7 60.2, 50 60.2, 61.9 59.2 M62 60 C63.8 58.6, 65.7 61, 66.5 65.7 M62.7 60.6 C67.1 59.5, 66.5 61, 66.7 66.2 M66 65.9 C66.7 83.1, 67.3 98.8, 65.6 122 M65.3 64.1 C64.8 79.5, 66.1 93.3, 66.4 120.9 M66 120 C64.6 122.3, 63.7 123.9, 60.7 126.2 M67.3 120.6 C64.9 121.3, 62.2 125, 59.7 121.7 M62.2 123.5 C47.7 125, 29.8 123.3, 22.2 125.3 M61 125 C52.3 123.8, 41.3 124.2, 21 123.8 M20 124 C18.9 125.8, 18 122.2, 14.3 118.6 M21.5 122.3 C17.8 126.1, 15 123.8, 18.3 121.2 M15.6 121.7 C18.1 99.7, 17.7 84.7, 16.4 65.3 M15.5 118.9 C15.2 98.5, 15.7 78.8, 16.3 64.6 M16 64 C16.7 63, 17.9 58.4, 21.3 58 M16.8 65.6 C17.5 60.6, 18.1 60.8, 21.6 61.7 M20 60 C20 60, 20 60, 20 60 M20 60 C20 60, 20 60, 20 60"/><path class="sk-l3 sk-thick" d="M32.5 92.9 C33.1 93, 35.6 94.9, 38.6 99.8 M31.9 91.5 C34.7 94.4, 36.8 97.8, 38.9 98.7"/><path class="sk-l3 sk-thick" d="M38.4 99.9 C42.5 94.3, 42.7 93.2, 52.7 82.5 M38.9 99.6 C43.8 92.1, 49.9 86.7, 52.7 83.9"/><path class="sk-f3" d="M77 60L119 60Q123 60 123 64L123 120Q123 124 119 124L77 124Q73 124 73 120L73 64Q73 60 77 60Z"/><path class="sk-l3" d="M75.4 59.6 C84.1 62.3, 94.2 61.3, 116.9 62.1 M77.6 59.6 C85.3 59.4, 94.8 59.8, 118.1 60.6 M119 60 C120.1 61.5, 123.6 62.4, 124.7 64.8 M117.1 59.9 C123.3 59.6, 123.4 59, 125 63.9 M123.9 63.2 C120.7 78.6, 123.4 98.6, 122.1 122 M123 64.6 C122.2 82.5, 124 101.2, 123.7 120.2 M123 120 C123.3 121.9, 123.8 126, 118 123 M123.9 118.7 C123.9 121.1, 120.6 122.2, 118.2 124.7 M118.9 126.1 C107.7 122.1, 99.8 122.1, 79.2 122.3 M118.3 125 C105.6 124.1, 90.2 124.1, 77.3 124.2 M77 124 C73.1 124.4, 74.9 121.6, 72.2 121.5 M77.6 122.5 C76.1 123.7, 74.8 123.2, 74.5 119.2 M73.9 120.8 C74.3 109.4, 73.1 94.3, 74.6 62.4 M72.4 120.8 C74.2 103.5, 73.3 86.3, 72 65 M73 64 C75 60.3, 73.5 60.5, 79.2 59.3 M75.1 63.5 C74.1 62.1, 75.1 58.7, 78.9 59.9 M77 60 C77 60, 77 60, 77 60 M77 60 C77 60, 77 60, 77 60"/><path class="sk-l3 sk-thick" d="M89.8 91.2 C90.7 93.9, 92.8 95.4, 95.4 99.4 M89.5 92.5 C91 94.1, 92.6 95.7, 95.5 99.4"/><path class="sk-l3 sk-thick" d="M96.1 100.9 C96.5 96, 100.4 94.2, 109.3 81.6 M94.9 99.4 C99.3 95.9, 102.4 90.8, 108.8 83"/><path class="sk-f3" d="M134 60L176 60Q180 60 180 64L180 120Q180 124 176 124L134 124Q130 124 130 120L130 64Q130 60 134 60Z"/><path class="sk-l3" d="M133.1 60.6 C142.2 58.7, 151.6 61.3, 177.9 61.2 M133.5 59.4 C145.3 60.9, 156.4 59.3, 176.5 59.8 M176 60 C180.8 60, 181.4 59.4, 178.4 64 M176 59.2 C179.6 59.7, 180.2 62.1, 178.3 61.6 M181.8 65 C180.5 78.5, 181 94, 178.7 121.9 M180.8 63 C179.6 85.5, 179.8 106.9, 181 119.4 M180 120 C181.9 121.4, 179.4 123.8, 175.4 124.3 M180.5 121.2 C177.9 120.9, 179.1 124.5, 176.7 122.6 M175.7 124.4 C163.8 123.5, 148.6 125.4, 136.1 123.8 M175.7 124.9 C165.1 124.4, 155.9 123.9, 133.6 124.6 M134 124 C131.8 123, 131.8 121.1, 130 119.9 M133.6 122.7 C129.4 126.4, 129.5 122.5, 130.7 122.2 M127.9 120 C129 103.6, 131.4 85.9, 128.3 63.9 M129.4 120.5 C129.5 106.3, 129.5 93.8, 129.9 63.2 M130 64 C128.8 62, 129.2 58.2, 132.6 60.6 M129 65.7 C130.7 63.7, 132.1 61.6, 136.2 58.2 M134 60 C134 60, 134 60, 134 60 M134 60 C134 60, 134 60, 134 60"/><path class="sk-l3 sk-thick" d="M144.9 91.7 C148.1 92.5, 147.6 95.9, 152.1 98.9 M146 92.4 C147.5 94.5, 150.1 96.6, 153.2 98.9"/><path class="sk-l3 sk-thick" d="M153.7 97.5 C154.6 97.7, 157.6 90.7, 165.9 85.1 M153 99.2 C157.5 94.2, 160.2 88.4, 165 82.2"/><path class="sk-f3" d="M191 60L233 60Q237 60 237 64L237 120Q237 124 233 124L191 124Q187 124 187 120L187 64Q187 60 191 60Z"/><path class="sk-l3" d="M190.7 61.6 C200.4 60.5, 208.9 58, 234.4 60.3 M191.7 59.2 C205.4 60.1, 220.1 61, 232.7 58.9 M233 60 C237.1 58.4, 234.8 60.9, 236.6 63.1 M234.9 58.5 C235.8 59.9, 237.1 60.2, 236.7 64.3 M235.3 62.3 C235.9 78.4, 238.6 93.9, 235.2 121.8 M236.4 63.5 C235.5 77.2, 236.2 90.2, 236.1 120.9 M237 120 C236.1 121, 235.1 125.9, 232.8 125.5 M237.1 119.3 C237 120.7, 237.6 121.7, 235.3 125.5 M232.4 122.6 C215.4 126.1, 201.8 125.3, 193.1 125.3 M233.1 124.9 C218.4 124.7, 202.6 123.8, 189.9 125 M191 124 C190.4 126, 188.8 120.6, 187.9 118.4 M189.7 122.9 C187.7 124.1, 189.3 121.9, 186.8 120.2 M186.3 119.2 C185.3 97.8, 186.8 77.5, 186.4 65.4 M186.3 120.2 C186.3 100.1, 187.2 78.9, 187.9 63.6 M187 64 C187 59.2, 189.3 60.4, 190.5 61.9 M187.3 63.6 C187.2 60.1, 189.1 59.4, 193.5 61.4 M191 60 C191 60, 191 60, 191 60 M191 60 C191 60, 191 60, 191 60"/><path class="sk-l3 sk-thick" d="M202.2 92.2 C203.6 93.4, 204.9 94.2, 208.9 98.5 M203.5 92.3 C205.2 94.6, 207.6 97.4, 209.8 99.6"/><path class="sk-l3 sk-thick" d="M211.3 98.5 C212.6 94.7, 214.9 91.3, 222.5 84.2 M209 98.9 C215.6 92.5, 220.2 85.9, 223.4 83.6"/><path class="sk-f3" d="M248 60L290 60Q294 60 294 64L294 120Q294 124 290 124L248 124Q244 124 244 120L244 64Q244 60 248 60Z"/><path class="sk-l3" d="M248.3 58.1 C258.5 58, 266.3 59.1, 291 59.4 M247.6 58.9 C257 59.3, 264.9 60.6, 291.1 60.3 M290 60 C293.4 61.3, 292.6 62.3, 294.7 62.3 M289.3 57.8 C292 60, 294 63.3, 295 62 M293.2 64.1 C295.7 78.3, 296.1 93.7, 296.1 121.8 M294.2 64 C292.9 80.2, 294.2 98.1, 293.4 120.2 M294 120 C294.7 120.5, 290.7 123.7, 290.2 122.4 M293.6 121.7 C296.1 120.5, 291 123.9, 288.7 123.5 M289.2 125.2 C279.8 123.2, 267.5 124.1, 250.1 122.4 M290.4 124.8 C280.1 125, 268.3 123.6, 248.5 123.1 M248 124 C244.6 124.6, 245.7 124.5, 245.7 121.2 M250.2 123.1 C245.9 121.7, 244.1 121.3, 243 118.1 M244.7 118.3 C245.9 103.2, 246.7 91.5, 244.6 62.5 M243.3 119.9 C243.9 103, 243.3 88.6, 243.6 64 M244 64 C245.3 60.9, 244.9 58.1, 248.4 58.9 M245.6 65.9 C243.8 61.6, 246.1 62.3, 245.7 59.7 M248 60 C248 60, 248 60, 248 60 M248 60 C248 60, 248 60, 248 60"/><path class="sk-l3 sk-thick" d="M259.5 92.7 C261.2 94.2, 262.1 94.6, 265.7 100.2 M260 92.2 C261.5 93.3, 263.5 95.2, 266.4 99.2"/><path class="sk-l3 sk-thick" d="M264.6 99.5 C270.7 96.4, 272.1 92.3, 279.1 83.3 M267.2 98.7 C269.3 94.3, 273.2 90.4, 279.6 82.8"/><path class="sk-f2" d="M305 60L347 60Q351 60 351 64L351 120Q351 124 347 124L305 124Q301 124 301 120L301 64Q301 60 305 60Z"/><path class="sk-l2" d="M305.9 59.1 C312.3 59.8, 323.7 60.2, 347.6 58.5 M305.8 60.9 C317.1 60.7, 328.6 60.1, 347.3 59.5 M347 60 C349.7 59.8, 350.5 59.3, 352.9 65.9 M348.2 61.5 C348.2 60.1, 350.8 61.3, 353.4 64.7 M351.2 65.9 C349.7 78.2, 352.2 93.5, 352.6 121.7 M352 64.5 C352.5 83.2, 352.1 103.8, 350.8 119.5 M351 120 C348.9 124.4, 350.8 125.8, 347.5 123.6 M350.2 119.8 C350 120.3, 349.4 126.2, 347.2 126.4 M345.9 123.4 C331.5 125.7, 320.7 124.1, 307.1 123.9 M347.8 124.8 C331.2 124.3, 317.2 124.6, 304.8 123.5 M305 124 C303.2 123.1, 302.6 123.9, 299.2 119.7 M306.3 123.4 C304.2 124.4, 298.9 120.7, 299.2 121.2 M303.1 121.9 C300.6 101.7, 300.6 78.7, 302.7 64 M300.2 119.5 C300.7 108, 301 96, 301.5 64.4 M301 64 C299.1 62.6, 300.6 60.2, 306.2 60.2 M299.4 63.7 C300.4 63.1, 303.1 60.1, 303 57.9 M305 60 C305 60, 305 60, 305 60 M305 60 C305 60, 305 60, 305 60"/><text class="sk-t sk-b" x="326" y="100" font-size="26" text-anchor="middle">=</text><path class="sk-f2" d="M362 60L404 60Q408 60 408 64L408 120Q408 124 404 124L362 124Q358 124 358 120L358 64Q358 60 362 60Z"/><path class="sk-l2" d="M361.7 58 C371.1 58.3, 377.8 59.9, 405.9 61.1 M361 60.1 C374.3 60.8, 386.4 59.6, 404.7 59.2 M404 60 C405 59.3, 407.7 62.7, 405.9 62.6 M404.3 61.3 C406.7 61.8, 406.1 62.4, 405.8 64 M408.5 62 C409.1 84.1, 407.9 108.4, 408 121.7 M407.8 64.7 C407.1 80.4, 407 98.2, 408.6 120.7 M408 120 C408 122.8, 407.3 123.6, 404.7 125.5 M407.1 122.1 C409.4 121.9, 408.6 125.3, 406.4 125.8 M405.8 124.3 C391.1 124.4, 376.4 121.9, 364.1 124.3 M404.2 124.8 C386.9 122.9, 370.8 124.5, 363 123.7 M362 124 C360.8 125.6, 359.6 122.3, 359.4 119.2 M360 123.4 C361.7 123.6, 356.8 120.5, 357.6 118.8 M359.1 118.6 C356.9 102.1, 358.1 84.9, 360.1 64.5 M357.9 120.2 C358.4 102.2, 357.5 83.6, 358.1 63.1 M358 64 C356.5 63.1, 358.6 60.9, 360.6 62.1 M356.9 63 C357.2 61.9, 358.4 57.7, 363.5 60.6 M362 60 C362 60, 362 60, 362 60 M362 60 C362 60, 362 60, 362 60"/><text class="sk-t sk-b" x="383" y="100" font-size="26" text-anchor="middle">=</text><path class="sk-f2" d="M419 60L461 60Q465 60 465 64L465 120Q465 124 461 124L419 124Q415 124 415 120L415 64Q415 60 419 60Z"/><path class="sk-l2" d="M417.4 61.2 C425.6 62.2, 436.4 60.6, 459.8 59.4 M418.4 59.3 C431.6 60.9, 444.2 61.3, 460 59 M461 60 C464.7 58.8, 465 61.7, 463.2 63.8 M460.5 61.1 C465.1 58.5, 466.4 63.4, 463.3 63.2 M465.8 62.6 C464.1 83.3, 463.7 100.9, 463.4 121.6 M465.8 64.9 C465.5 77.7, 465.5 92.6, 464.2 119.7 M465 120 C467 121.2, 463.9 125.8, 461.8 123 M464 120 C463.7 123.6, 462.7 124.3, 460.6 125.1 M461.2 125.2 C446.3 123, 432.2 124, 421.1 124.8 M460.5 124.8 C451.1 123.7, 441.1 124.5, 419 123.8 M419 124 C418.3 123.7, 416.5 120.7, 415.2 118.7 M418.2 123.5 C414 122.8, 414.7 120.3, 416 121.5 M415.1 119.8 C416.1 102.4, 414 86.6, 413.1 65 M415.6 120.8 C414.6 107.6, 414.7 93.6, 414.6 63.9 M415 64 C414 59.3, 416.6 61.7, 419.3 59.6 M414.3 62.3 C414.1 60.8, 418.7 60.4, 418.9 58.4 M419 60 C419 60, 419 60, 419 60 M419 60 C419 60, 419 60, 419 60"/><text class="sk-t sk-b" x="440" y="100" font-size="26" text-anchor="middle">=</text><path class="sk-fbad" d="M476 60L518 60Q522 60 522 64L522 120Q522 124 518 124L476 124Q472 124 472 120L472 64Q472 60 476 60Z"/><path class="sk-lbad" d="M477.6 60.1 C484.4 61.7, 495 61.3, 518.2 62 M475.8 60.7 C491.1 59.9, 504.2 59.7, 517.4 60.9 M518 60 C520 58.3, 522.3 60.8, 520.6 65 M516.6 60.8 C518.5 60.3, 521.7 59.4, 520.7 62.4 M523.1 63.2 C523.5 78.1, 523.8 93.4, 523.2 121.6 M521.5 65.1 C522.4 77.1, 522.6 89.3, 522.1 120.9 M522 120 C521.6 124, 520.4 123.6, 518.9 124.9 M520.8 117.9 C523.1 125.2, 521.9 123.4, 519.8 124.4 M516.7 126 C501.5 122.8, 483.5 122.9, 478.1 125.3 M516.9 124.8 C506.9 124.6, 494.7 124.4, 475.1 123.9 M476 124 C471.5 126.1, 473.5 123.4, 471.1 118.1 M476.3 123.6 C471.5 122, 472.7 125.2, 474.4 119.1 M471.1 121 C470.8 107.1, 470 92.7, 470.4 65.5 M471.1 119.2 C472.2 99.6, 471.2 81.1, 471.2 64.8 M472 64 C471.4 59.8, 474.7 58, 478.1 61.5 M471.7 66 C470.9 59.6, 474 58, 474.3 61.1 M476 60 C476 60, 476 60, 476 60 M476 60 C476 60, 476 60, 476 60"/><path class="sk-lbad sk-thick" d="M488.3 82 C493.3 86.8, 494.4 91.3, 507.5 101.2 M488.1 82.9 C494.6 89.5, 499.7 95, 505.9 101.6"/><path class="sk-lbad sk-thick" d="M505.1 80.8 C501.6 85.8, 499.7 91.5, 486.4 99.5 M506.5 82.1 C499 89.7, 492.8 97.1, 488.4 101.4"/><path class="sk-fbad" d="M533 60L575 60Q579 60 579 64L579 120Q579 124 575 124L533 124Q529 124 529 120L529 64Q529 60 533 60Z"/><path class="sk-lbad" d="M530.8 61.1 C542.6 58.1, 548 61.3, 574.8 61.1 M533.9 60.4 C548.9 60.3, 565.8 60.3, 575.8 60.1 M575 60 C576.3 61.1, 580.1 62.2, 578.8 64.2 M575.5 60.1 C579.8 60.4, 578.5 62.5, 579.1 65.2 M581 65 C578.9 77.9, 581.4 88.8, 579.7 121.5 M579.3 63.4 C579.8 80.1, 578.3 95, 579.4 120.2 M579 120 C580.2 123.5, 576.1 125.7, 576.3 126.1 M577.4 120.4 C577.1 125, 575.3 125.6, 573.2 122.3 M573.4 124.3 C565.9 124.2, 553.5 121.8, 535.1 122.4 M574.3 124.7 C560.2 124.9, 543.6 124.3, 533.6 124.3 M533 124 C530.1 124.7, 530.4 122.9, 528.9 121 M532.4 123.8 C529.8 124.7, 527.4 124.6, 530.6 122.2 M529.4 120.2 C531.5 101.3, 529.8 84.3, 528.6 62.6 M528.1 118.9 C529 104.6, 528.8 88.6, 529.1 63 M529 64 C529.6 61.5, 530.3 60.1, 531.6 58.4 M530 63.8 C527.5 61.1, 531 60.8, 531.6 59.4 M533 60 C533 60, 533 60, 533 60 M533 60 C533 60, 533 60, 533 60"/><path class="sk-lbad sk-thick" d="M545.9 82.9 C547.2 88.5, 551.9 92.2, 564.1 100.3 M544.1 82.6 C549.6 86.4, 553.3 89.8, 562.1 100.8"/><path class="sk-lbad sk-thick" d="M562.7 81.8 C559.9 87.4, 557.1 87.9, 543 102.9 M562.5 84 C558.9 86.7, 553.9 92, 544.5 100.5"/><text class="sk-t sk-b" x="300" y="36" font-size="20" text-anchor="middle">ten proposals</text><text class="sk-t sk-c3 sk-b" x="155" y="158" font-size="20" text-anchor="middle">5 ran</text><text class="sk-t" x="155" y="186" font-size="20" text-anchor="middle">best score 48.0%</text><text class="sk-t sk-c2 sk-b" x="384" y="158" font-size="20" text-anchor="middle">3 copies</text><text class="sk-t" x="384" y="186" font-size="20" text-anchor="middle">of old code</text><text class="sk-t sk-cbad sk-b" x="528" y="158" font-size="20" text-anchor="middle">2 crashed</text><text class="sk-t" x="528" y="186" font-size="20" text-anchor="middle">in the check</text><text class="sk-t sk-cq" x="300" y="232" font-size="19.5" text-anchor="middle">one of the 5 that ran holds a bug that helped</text></svg><figcaption>What happened to the ten proposals of the small model. Five ran, three were copies of earlier code, and two crashed in the check.</figcaption></figure>

Candidate 004 changed the `CONFIG` line of its parent: 5 random examples instead of 8, labels as words, and a longer instruction. It also turned on the coverage block, and it rewrote one line of it:

```text
-        return [self.nearest(text, 1, keep=lambda l, x=label: l == x)[0]
+        return [self.nearest(text, 1, keep=lambda l: True)[0]
```

The old line fetched the nearest example *of each label*. The new line fetches the nearest example of *any* label, ten times. So every prompt now starts with the same message, repeated ten times:

```text
Examples:
Message: What is the fee charged for using my card?
Label: card payment fee charged
Message: What is the fee charged for using my card?
Label: card payment fee charged
Message: What is the fee charged for using my card?
Label: card payment fee charged
```

This is a bug, and it still raised the score from 42.0% to 48.0%. Other things changed too, so we cannot tell which change helped. One guess: by accident, it puts the single most similar stored message into the prompt, with a lot of weight. That is a crude form of the retrieval that the scripted proposer found on purpose. The validation check cannot catch it, because the code runs and returns valid labels.

The other proposals show the same pattern. Candidate 005 passes a label name, `pending_card_payment`, into every prompt as an extra line, and it drops to 36.0%. Candidates 006, 010 and 012 differ from 004 only in comments and in an unused test line at the end of the file. So they give exactly the same 48.0%. Our duplicate check ignores comments, but not code that never runs.

> [!PAPER] · §1
> [![Section 1: the choice of coding agent rather than raw LLM matters because the amount of experience quickly exceeds context limits, so the proposer must decide what to inspect; it retrieves files via standard operations such as grep and cat](/img/papers/meta-harness/p6-coding-agent.png)](/img/papers/meta-harness/p6-coding-agent.png)
>
> **What it says:** a coding agent, not a raw LLM, matters because "the amount of experience quickly exceeds context limits". The proposer must "decide what to inspect" and gets files "via standard operations such as grep and cat".
>
> **What it means:**
>
> Our small proposer is exactly the raw LLM that this sentence warns about. It reads what we paste into its prompt, and it cannot run its own code to test an idea. It cannot `grep` the traces for a pattern. It writes the file in one pass, with one more try if the check fails.
>
> So this result is not a test of Meta-Harness. It is a test of the weakest proposer that still fits the loop. The loop handled it as designed: it rejected the broken files and kept the scores honest.

> [!PAPER] · Appendix A.1
> [![Appendix A.1 and Table 8: the proposer reads a median of 82 files per iteration, range 69 to 99, roughly evenly split between harness source code and execution traces](/img/papers/meta-harness/p6-table8.png)](/img/papers/meta-harness/p6-table8.png)
>
> **What it says:** in the TerminalBench-2 run, the proposer reads "a median of 82 files per iteration" (range 69 to 99). About 41% are harness source code and 40% are execution traces. Its access is "non-Markovian": it reads far back in the history, not only the latest parent.
>
> **What it means:**
>
> Our small proposer asked for 1 to 3 files per proposal, plus the best harness that we always show. Once it named no real file at all. The paper's agent read a median of 82 files per iteration, and ours made two proposals per iteration. So ours read far less.
>
> It also used little of what it read. Its `IDEA:` lines are general ("Add more diverse prompts"). Only one names a confusion between two labels. That confusion is not in the traces that it was given, and its file was a copy of earlier code.
>
> The scripted proposer read less, only the best candidate's traces. But it turned three counts from them into a targeted edit. Reading is only useful when the reader can draw a conclusion.

> [!PAPER] · §3
> [![Footnote 1 of Section 3: based on earlier exploration, the authors think this workflow only became practical recently, following major improvements in coding-agent capabilities around early 2026](/img/papers/meta-harness/p6-footnote.png)](/img/papers/meta-harness/p6-footnote.png)
>
> **What it says:** the authors think the workflow "only became practical recently", after major gains in coding agents around early 2026.
>
> **What it means:**
>
> This footnote fits our result. The loop is short; the proposer does the real work. With a 1.5B model, the loop does not find a better harness than fixed rules. The footnote only says that the authors base their view on earlier exploration; it gives no numbers.

On the test set, the LLM run's best candidate also scores below the scripted one. Here we tested only the seeds and the frontier, so candidate 005 is missing:

```text
== test set (100 messages) for 7 candidates
  000_zero_shot                                search  32.0%  test  38.0%  gap  -6.0   (frontier)
  001_few_shot_8                               search  42.0%  test  42.0%  gap  +0.0   (frontier)
  002_few_shot_all                             search  26.0%  test  29.0%  gap  -3.0
  004_llm_t1_1                                 search  48.0%  test  46.0%  gap  +2.0   (frontier)
  006_llm_t2_1                                 search  48.0%  test  46.0%  gap  +2.0   (frontier)
  010_llm_t4_1                                 search  48.0%  test  46.0%  gap  +2.0   (frontier)
  012_llm_t5_1                                 search  48.0%  test  46.0%  gap  +2.0   (frontier)
selected by search accuracy: 004_llm_t1_1 search 48.0% test 46.0%
total 31.8 min, 1100 task-model calls
```

| Proposer | Candidates evaluated | Best search | Its test score | Proposal time |
|---|---|---|---|---|
| none (best seed, few-shot 8) | 3 | 42.0% | 42.0% | |
| scripted rules | 10 | 58.0% (012) | 50.0% | under 1 second |
| Qwen2.5-1.5B-Instruct | 5 of 10 | 48.0% (004) | 46.0% | 111 to 413 seconds per iteration |
| best scripted candidate on test (006) | | 56.0% | 55.0% | |

## The API proposer, for readers with a key

The package has two more proposers that we did not run.

`ChatAPIProposer` does the same two steps as the local proposer, but it sends them to any chat endpoint that speaks the common `/chat/completions` protocol. Only the `chat` method changes:

```python
    def chat(self, prompt, max_new_tokens, seed):
        body = {'model': self.model, 'temperature': self.temperature, 'max_tokens': max_new_tokens, 'seed': seed,
                'messages': [{'role': 'system', 'content': SKILL}, {'role': 'user', 'content': prompt}]}
        req = urllib.request.Request(f'{self.base}/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json',
                                              'Authorization': f'Bearer {self.key}'})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)['choices'][0]['message']['content']
```

`AgentCLIProposer` is our version of the paper's setup. It writes `SKILL.md` into the run folder and starts a coding agent there, with its own file tools. The agent writes its harnesses into `pending/`, and the loop collects, validates and evaluates them. To use either one:

```bash
export MH_API_BASE=https://<provider>/v1 MH_API_KEY=... MH_API_MODEL=<model>
python run.py --proposer api --iters 10 --k 2 --name api-1

export MH_AGENT_CMD='<your-agent-command> --print {prompt}'
python run.py --proposer agent-cli --iters 10 --k 2 --name agent-1
```

Our results do not predict what such a run would find. The paper's proposer is Anthropic's coding agent with Opus 4.6, and it read a median of 82 files per iteration. Such a proposer can do what our rules cannot. It can notice the coverage bug, invent a strategy that is not a knob, and test a change before it hands it in. Whether it would beat our rules on this task is open.

## What our small version cannot show

- **The scale.** The paper evaluates about 60 harnesses per run and up to 10,000,000 tokens of diagnostic information per evaluation. Our runs evaluate 13 and 8 candidates, and each trace file holds 50 records that fit in a text editor.
- **A strong proposer.** Our only LLM proposer has 1.5B parameters and no tools. It cannot test the result of its own edits. Section 1 of the paper says that a proposer must "validate edits through direct interaction with the codebase".
- **Statistical confidence.** One search-set message is 2 points and one test message is 1 point. Most of our differences are a few messages. We ran each search once, with one seed.
- **The paper's numbers.** We use a different model (Qwen2.5-0.5B, not GPT-OSS-120B) and 10 of Banking77's 77 intents. None of our accuracies are comparable with Tables 2 to 5.

What it does show is the machinery. Each piece of Figure 2 and Algorithm 1 is a small, testable function. Traces explain results that scores hide, such as candidate 005 and the coverage bug of candidate 004. And the search-test gap appears even in a loop of 13 candidates.

> [!TAKEAWAYS] Key takeaways
> - **A 1.5B proposer reached 48.0%** on the search set and 46.0% on the test set. Our fixed rules reached 58.0% and 50.0%.
> - **Half of its ten proposals failed:** 2 crashed and 3 were copies of earlier code.
> - **Its best file contains a bug.** One example is repeated ten times, and our check does not see it, because the code runs.
> - **The loop did its job:** it rejected broken files and kept the scores honest. The proposer decides what the loop can find.
> - **This is not a test of the paper's claim,** which needs a strong agent that can search files and test its own edits.

## Check yourself

<details><summary>Three candidates differ from 004 only in comments or in code that never runs. Why did the duplicate check let them pass?</summary>

It ignores comments and spaces, but it cannot tell that a line never runs. Their text was different, so they were evaluated, and they gave exactly the same 48.0%.

</details>

<details><summary>How would a proposer with full access to the traces notice the coverage bug?</summary>

It would open a prompt and see the same message ten times. The score, which went up, gives no hint.

</details>

**Try it yourself.** Write one more line for the check `validate()` that would catch the repeated example. (Hint: during the check, a fake model receives every prompt. Let it collect the lines that start with `Message:` and complain if one occurs twice.)

You have reached the end of the series. For the whole story in one sitting, read [the whole paper on one page](harness-the-whole-paper-on-one-page.md).

## The paper and the code

[arXiv 2603.28052](https://arxiv.org/abs/2603.28052) · [Project page](https://yoonholee.com/meta-harness/) · [Our code](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/meta-harness)
