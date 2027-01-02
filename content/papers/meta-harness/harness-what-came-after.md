---
title: "What Came After: Five Papers That Changed the Loop"
description: "A prediction for every edit, a gate that protects what works, a loop with one comparison per step, a strict re-evaluation, and a harness that moves into the weights."
part: 5.3
covers: "AHE (2604.25850), Self-Harness (2606.09498), RHI (2607.15524), Rethinking (2607.12227), Harness-Zero (2609.24974)"
date: 2026-10-18
tags: [agents, harness-engineering, overfitting, evaluation, self-improvement]
---

An edit fixes three tasks and breaks one. Do you keep it? Meta-Harness stores it with its score, which went up by two tasks, and lets its proposer choose what to change next. Another method asks where the broken task was. If it was in a second, hidden group of tasks, the edit is thrown away.

**Meta-Harness** lets a strong agent write the code around a language model, its **harness**, and it has three weak points. All its results use [one strong proposer](harness-inside-a-search-run.md#one-strong-proposer). Each step is expensive. And on one benchmark it [searched and scored on the same tasks](part-5-limits-and-what-came-after.md#terminalbench-2-search-and-test-on-the-same-tasks). This page reads five later papers, each from its own PDF, and asks which weak point each one repairs.

## What came after

Each paper takes up a different limit.

<figure class="fig sketch"><svg viewBox="0 0 600 450" role="img" aria-label="The search loop: the proposer writes an edit, a gate decides, an evaluation scores it, a store keeps it. AHE adds a prediction to the edit. Self-Harness adds a gate. RHI compares with one harness only. Rethinking uses unseen tasks. Harness-Zero moves the harness into the weights."><path class="sk-f1" d="M32 24L168 24Q180 24 180 36L180 86Q180 98 168 98L32 98Q20 98 20 86L20 36Q20 24 32 24Z"/><path class="sk-l1" d="M29.8 22.6 C61.1 25.2, 86.5 24.9, 166.3 22.6 M31.4 23.8 C78.5 25.4, 127.7 25.4, 167.9 23.2 M168 24 C175.1 22.6, 179.7 27.7, 180.5 37.7 M168.7 24.6 C178.4 23.5, 180.5 27.7, 180.7 38.2 M180 37.9 C180.7 53.3, 181.3 67.1, 179.6 88 M179.3 36.1 C178.9 49.9, 180.2 62.1, 180.4 86.9 M180 86 C178.6 93.7, 175.1 97.9, 166.7 100.2 M181.3 86.6 C178.9 92.7, 173.5 99, 165.7 95.7 M168.2 97.5 C119.4 99.8, 67.1 98.1, 34.2 99.3 M167 99 C135.5 97.4, 101.7 97.8, 33 97.8 M32 98 C25.6 99.8, 22 93.5, 18.3 84.6 M33.5 96.3 C24.5 100.1, 19 95.1, 22.3 87.2 M19.6 87.7 C22.1 67.7, 21.7 54.7, 20.4 37.3 M19.5 84.9 C19.2 66.7, 19.7 49.3, 20.3 36.6 M20 36 C20.7 29.7, 24.5 22.4, 33.3 22 M20.8 37.6 C21.5 27.3, 24.8 24.8, 33.6 25.7 M32 24 C32 24, 32 24, 32 24 M32 24 C32 24, 32 24, 32 24"/><text class="sk-t sk-b" x="100" y="55" font-size="20" text-anchor="middle">proposer</text><text class="sk-t" x="100" y="80.6" font-size="20" text-anchor="middle">writes an edit</text><path class="sk-f2" d="M232 24L368 24Q380 24 380 36L380 86Q380 98 368 98L232 98Q220 98 220 86L220 36Q220 24 232 24Z"/><path class="sk-l2" d="M232.9 25.9 C258.6 22.1, 288.1 23.1, 367.6 25.3 M231.8 23 C283 22.6, 332.5 24.2, 368.4 22.9 M368 24 C377.8 22.1, 380 26.7, 380.9 34.5 M367.8 24.4 C374.8 25.2, 378.8 28.7, 381.1 37.4 M380.3 34.1 C378.7 48.5, 380 60.4, 378 88 M380.3 36.3 C380.2 47.4, 379.4 57.1, 379 85.9 M380 86 C380.7 92, 374.6 100.1, 366.8 97.7 M381.1 84.5 C381.3 94.3, 375.7 98.1, 367.9 100 M366.6 98.4 C315.4 97.3, 261.5 99.1, 234.2 99.7 M368.6 99 C331 98.4, 291.8 97.9, 232 97.9 M232 98 C226.1 97.9, 222 91.9, 221.5 84.1 M230.3 96.4 C224.9 99.3, 219.9 94.9, 218.6 84.8 M218.6 84.5 C219.9 72.2, 220.7 56, 220.8 37.8 M220.2 85.5 C219.9 71.6, 219.2 58.1, 219.9 35.2 M220 36 C221.1 25.8, 225.6 23.1, 230.6 23.9 M221.2 36.9 C221.4 26.1, 223.1 22.4, 232 23.5 M232 24 C232 24, 232 24, 232 24 M232 24 C232 24, 232 24, 232 24"/><text class="sk-t sk-b" x="300" y="55" font-size="20" text-anchor="middle">evaluation</text><text class="sk-t" x="300" y="80.6" font-size="20" text-anchor="middle">on tasks</text><path class="sk-f3" d="M432 24L568 24Q580 24 580 36L580 86Q580 98 568 98L432 98Q420 98 420 86L420 36Q420 24 432 24Z"/><path class="sk-l3" d="M431.7 24.7 C460.4 22.6, 485.3 24.8, 568.9 23.5 M432.2 24.4 C485.3 23.5, 539.5 24.4, 568.9 24.9 M568 24 C576.1 26, 580.3 30.1, 581.3 35.7 M567 24.1 C576.2 21.9, 582.1 29.7, 581.6 36.7 M580.6 34.7 C581.1 53.7, 578.7 73.7, 580.8 88 M579 36.5 C580.1 55, 579.6 74.3, 579.9 84.9 M580 86 C578.3 94.8, 574.2 97.8, 566.9 99.6 M581 86.8 C578.6 95.9, 577.9 97.2, 570.1 99.3 M569.5 99.3 C538.6 98.4, 510.2 99.4, 434.2 95.8 M568 99 C526.5 97.1, 484.1 98, 431.1 98.1 M432 98 C422.3 96, 422 94.6, 420.4 88 M431.4 96.4 C425.4 98.5, 420.8 94.7, 420.1 87.5 M421.9 85.7 C417.7 72.3, 419.7 61.7, 421.2 33.9 M420.9 86.2 C420.5 66.5, 420.8 47, 419.5 36.1 M420 36 C421.5 26.4, 422.2 23.8, 432.4 25.8 M421.7 36.2 C421.2 30, 426.5 25.1, 430.4 26.2 M432 24 C432 24, 432 24, 432 24 M432 24 C432 24, 432 24, 432 24"/><text class="sk-t sk-b" x="500" y="67.8" font-size="20" text-anchor="middle">keep it?</text><path class="sk-l0" d="M182.4 60.6 C189.1 63.2, 197.2 62.2, 213.9 63.1 M184.6 60.6 C190.2 60.3, 197.5 60.7, 215.1 61.6"/><path class="sk-l0" d="M216.6 60.5 C214 62.7, 212.3 64.1, 204.6 67.8 M216.3 61.4 C213.7 63, 211.1 64.5, 204.7 67.8"/><path class="sk-l0" d="M216.1 61.6 C213.1 59.6, 211.3 58.8, 205 53.8 M215.7 61.1 C213.2 59.6, 210.3 57.6, 204.9 54.3"/><path class="sk-l0" d="M383.1 61.6 C390.2 59.8, 397.6 62.4, 417.9 62.2 M383.5 60.4 C392.6 61.8, 400.8 60.3, 416.5 60.8"/><path class="sk-l0" d="M415.2 60.8 C414.3 61.7, 410.8 64.4, 404.4 67.5 M416 61.3 C412.3 63.1, 409.4 65.1, 405.2 67.5"/><path class="sk-l0" d="M416.3 60.4 C413.5 60.1, 411.4 57.5, 404.9 55 M416.1 61 C412.6 59, 408.6 56.6, 404.6 54"/><path class="sk-l0 sk-dash" d="M500.2 101.9 C495.5 108.3, 504 133, 470.7 140.4 C437.3 147.8, 357.2 146.4, 300.3 146.5 C243.4 146.5, 162.6 148, 129.2 140.6 C95.9 133.3, 105.1 108.8, 100.1 102.4 M499.2 101 C494.5 107.2, 503.5 131.7, 470.3 139 C437 146.3, 356.7 144.9, 299.8 144.9 C243 144.9, 162.5 146, 129 138.9 C95.5 131.9, 103.9 109.2, 99.1 102.9"/><path class="sk-l0" d="M99.4 102.2 C101.4 103.6, 103.4 104.8, 109.4 109.9 M100.4 102.2 C103.4 105, 107 108.2, 110 110.7"/><path class="sk-l0" d="M100.6 101.7 C99.6 104.1, 98.9 106.7, 97.1 115.1 M99.7 101.9 C99.4 106.8, 98.2 111.5, 97.5 114.9"/><path class="sk-f1" d="M28 168L188 168Q196 168 196 176L196 206Q196 214 188 214L28 214Q20 214 20 206L20 176Q20 168 28 168Z"/><path class="sk-l1" d="M28.3 166.1 C62.1 166.2, 93.5 167.4, 189 167.4 M27.6 166.9 C61.3 167, 93.4 168.3, 189.1 168.3 M188 168 C194.1 169.3, 194.6 171.6, 196.7 174.3 M187.3 165.8 C192.7 168, 196 172.6, 197 174 M195.2 176.1 C197.5 183.4, 197.8 191.9, 198.1 207.8 M196.2 176 C194.9 184.4, 196.2 194.5, 195.4 206.2 M196 206 C196.7 209.2, 191.4 213.7, 188.2 212.4 M195.6 207.7 C198.1 209.2, 191.6 213.9, 186.7 213.5 M187.2 215.2 C148.6 212.7, 106.9 213.7, 30.1 212.4 M188.4 214.8 C147.7 216.4, 105.5 215, 28.5 213.1 M28 214 C21.9 214.6, 21.7 213.1, 21.7 207.2 M30.2 213.1 C23.3 211.7, 20.1 210, 19 204.1 M20.7 204.3 C21.6 196.3, 22.4 191.7, 20.6 174.5 M19.3 205.9 C20.1 196.5, 19.5 189.6, 19.6 176 M20 176 C21.3 170.2, 22.3 166.1, 28.4 166.9 M21.6 177.9 C19.8 170.9, 23.4 170.3, 25.7 167.7 M28 168 C28 168, 28 168, 28 168 M28 168 C28 168, 28 168, 28 168"/><text class="sk-t sk-b" x="108" y="197.8" font-size="20" text-anchor="middle">AHE</text><text class="sk-t" x="214" y="198" font-size="20" text-anchor="start">every edit carries a prediction</text><path class="sk-f3" d="M28 223L188 223Q196 223 196 231L196 261Q196 269 188 269L28 269Q20 269 20 261L20 231Q20 223 28 223Z"/><path class="sk-l3" d="M27.1 224.4 C59.6 226.4, 90.7 224.3, 185.9 225 M28 223.3 C64.1 223, 101.5 223.6, 187.3 223.1 M188 223 C192.4 223.8, 194.9 225.6, 197.1 230.5 M186.5 225 C194.1 224.7, 194.2 223.6, 197.5 233.3 M195.6 231.7 C194.6 241, 195.7 255, 196.5 262.7 M195 231.2 C195.9 237.9, 197.4 246.4, 196.3 260.2 M196 261 C194.3 266.9, 195.4 270.9, 188.3 269.3 M195.5 260.6 C195.4 265.8, 193.8 268, 188.9 267.8 M190 271.1 C144 269.2, 100.1 269.3, 30.1 267.9 M187.8 269.8 C142.4 270.2, 93.9 270.1, 27.5 268.3 M28 269 C22.5 267.6, 21.7 266.5, 20.6 261.7 M26.9 268.2 C23.7 271, 21 264.8, 20.4 261.8 M19.7 260.5 C19.6 255, 21.5 246.5, 21 230 M20 261.5 C20.6 248.6, 18.9 237.9, 19.1 231.9 M20 231 C21.7 225.8, 23.3 221.8, 30.1 223.8 M22 232.1 C19.7 224.8, 21.7 222.9, 29.2 225.4 M28 223 C28 223, 28 223, 28 223 M28 223 C28 223, 28 223, 28 223"/><text class="sk-t sk-b" x="108" y="252.8" font-size="20" text-anchor="middle">Self-Harness</text><text class="sk-t" x="214" y="253" font-size="20" text-anchor="start">no split may get worse</text><path class="sk-f2" d="M28 278L188 278Q196 278 196 286L196 316Q196 324 188 324L28 324Q20 324 20 316L20 286Q20 278 28 278Z"/><path class="sk-l2" d="M25.8 278.3 C61.4 277.9, 92.3 277.1, 187.3 278.3 M28.4 277.5 C66.9 279, 107.3 279, 187.8 277.8 M188 278 C195.1 278.3, 195.2 279.7, 197.5 286.7 M190 279.8 C195.5 276.4, 197.5 279.6, 198 287.5 M195.9 287.3 C197 297, 194.4 306.1, 194.9 317.7 M196 286.4 C196.2 291.4, 195.6 298.3, 194.9 316.4 M196 316 C196.3 320.3, 194.9 323.6, 188.4 326.2 M195.4 317.9 C197.7 322.4, 190.9 322.1, 186.1 322.1 M188.5 322.5 C139.4 325.8, 93.3 325, 30.1 323.4 M187.2 324.8 C134.8 322, 84.5 321, 28.7 323.4 M28 324 C23 325.1, 21.6 319.8, 19.4 316.2 M28.1 323.3 C24.1 325.2, 22 319.6, 21.8 314.5 M18.7 316.7 C21.9 303.3, 20.7 293.6, 21.3 285.5 M20.7 314.9 C19 306.6, 20.5 298.2, 20.9 285.5 M20 286 C22.1 281.3, 24.3 277.5, 27.5 276.3 M18 286.4 C19.5 278.6, 25.1 275.5, 27.6 278.1 M28 278 C28 278, 28 278, 28 278 M28 278 C28 278, 28 278, 28 278"/><text class="sk-t sk-b" x="108" y="307.8" font-size="20" text-anchor="middle">RHI</text><text class="sk-t" x="214" y="308" font-size="20" text-anchor="start">compare with the last one only</text><path class="sk-f2" d="M28 333L188 333Q196 333 196 341L196 371Q196 379 188 379L28 379Q20 379 20 371L20 341Q20 333 28 333Z"/><path class="sk-l2" d="M28.9 332.1 C58.9 333.7, 93.9 334.1, 188.6 331.5 M28.8 333.9 C71.9 332.9, 115.3 332.4, 188.3 332.5 M188 333 C193.4 332.8, 195.5 333.7, 197.9 342.9 M189.2 334.5 C191.9 333.1, 195.8 335.7, 198.4 341.7 M196.2 342.9 C194.9 348.5, 197.4 357.3, 197.6 372.7 M197 341.5 C197.2 350.9, 196.9 362.2, 195.8 370.5 M196 371 C193.9 378.1, 194.5 380.8, 188.5 378.6 M195.2 370.8 C195 374, 193.1 381.2, 188.2 381.4 M186.9 378.4 C134.9 382.2, 86.4 380.6, 30.1 378.9 M188.8 379.8 C129.5 378, 72.9 378.3, 27.8 378.5 M28 379 C23.6 378.1, 21.6 377.6, 18.2 370.7 M29.3 378.4 C24.6 379.4, 17.9 374.4, 18.2 372.2 M22.1 372.9 C19.8 362.1, 19.8 348.4, 21.7 341 M19.2 370.5 C19.6 364.7, 19.8 358.5, 20.5 341.4 M20 341 C18.1 336.9, 20.9 333.2, 29.2 333.2 M18.4 340.7 C19.4 337.5, 23.4 333.1, 26 330.9 M28 333 C28 333, 28 333, 28 333 M28 333 C28 333, 28 333, 28 333"/><text class="sk-t sk-b" x="108" y="362.8" font-size="20" text-anchor="middle">Rethinking</text><text class="sk-t" x="214" y="363" font-size="20" text-anchor="start">score on unseen tasks</text><path class="sk-f4" d="M28 388L188 388Q196 388 196 396L196 426Q196 434 188 434L28 434Q20 434 20 426L20 396Q20 388 28 388Z"/><path class="sk-l4" d="M27.7 386 C60.7 385.2, 91.1 386.8, 189.9 389.1 M27 388.1 C74.7 388.9, 121.1 387.7, 188.7 387.2 M188 388 C191.7 387.3, 195.7 392.1, 193.9 394.6 M188.3 389.3 C193.3 389.8, 194.1 391.7, 193.8 396 M196.5 394 C197.2 406.1, 196.1 420.4, 196 427.7 M195.8 396.7 C195.3 404.4, 195.1 414, 196.6 426.7 M196 426 C196 431.5, 194 433.6, 188.7 435.5 M195.1 428.1 C197.4 430.6, 195.3 435.3, 190.4 435.8 M189.8 434.3 C134.7 434.5, 79.6 432, 30.1 434.3 M188.2 434.8 C124.2 431.8, 61.3 433.4, 29 433.7 M28 434 C24.1 435.6, 21.6 431, 21.4 425.2 M26 433.4 C25 433.6, 18.8 429.2, 19.6 424.8 M21.1 424.6 C18.6 416.4, 19.7 407.5, 22.1 396.5 M19.9 426.2 C20.1 416.7, 19.2 406.8, 20.1 395.1 M20 396 C18.5 392.5, 21.9 388.9, 26.6 390.1 M18.9 395 C19.2 391.3, 21.7 385.7, 29.5 388.6 M28 388 C28 388, 28 388, 28 388 M28 388 C28 388, 28 388, 28 388"/><text class="sk-t sk-b" x="108" y="417.8" font-size="20" text-anchor="middle">Harness-Zero</text><text class="sk-t" x="214" y="418" font-size="20" text-anchor="start">teach the gains to the weights</text></svg><figcaption>One loop, five repairs. Each paper changes another place of the loop: the edit, the gate, the comparison, the exam, or what happens with the harness at the end.</figcaption></figure>

| Paper (arXiv) | Who proposes the new harness | What it changes |
|---|---|---|
| Agentic Harness Engineering, 2604.25850 | agents on the same base model as the task agent | structured evidence, and a prediction for every edit |
| Self-Harness, 2606.09498 | the task model itself | a held-out regression gate before any edit is kept |
| Recursive Harness Self-Improvement, 2607.15524 | an optimizer model, from pairwise judgments | one comparison per step instead of a population |
| Rethinking the Evaluation of Harness Evolution, 2607.12227 | (an evaluation study) | matched budgets and a held-out task split |
| Harness-Zero, 2609.24974 | a coding agent with written skills | trains the harness gains into the model weights |

## Agentic Harness Engineering (April 2026)

> [!PAPER] Lin et al. (2026), Agentic Harness Engineering · Abstract
> [![The abstract of Agentic Harness Engineering, with component observability, experience observability distills millions of raw trajectory tokens, decision observability pairs every edit with a self-declared prediction, and from 69.7% to 77.0% highlighted](/img/papers/meta-harness/p5-ahe-abstract.png)](/img/papers/meta-harness/p5-ahe-abstract.png)
>
> **What it says:** AHE is a closed loop with three kinds of "observability". Every editable part of the harness is a file. Millions of trace tokens are condensed into layered reports. Each edit carries "a self-declared prediction" that the next round checks. Ten iterations lift pass@1 on TerminalBench-2 "from 69.7% to 77.0%".
>
> **What it means:**
>
> Meta-Harness gives the proposer raw files and lets it decide what to read. AHE adds structure around the same idea. An "Agent Debugger" first reads the traces and writes a report per task, so the proposer starts from root causes instead of 10 million raw tokens. And every edit must state which tasks it should fix and which it might break.
>
> AHE also cites Meta-Harness as one of the few methods that evolve a whole harness, not only its prompt. Its task agent, debugger and evolve agent all use one model, GPT-5.4, so the gain does not need a stronger helper. Like Meta-Harness on TerminalBench-2, AHE evolves on all 89 tasks and reports on them. It then tests the frozen harness on SWE-bench Verified and on other models.

> [!PAPER] Lin et al. (2026), Agentic Harness Engineering · §4.4.2
> [![A paragraph of the AHE paper, with regression precision of 11.8% and regression-recall of 11.1% and most upcoming regressions go unforeseen highlighted](/img/papers/meta-harness/p5-ahe-blind.png)](/img/papers/meta-harness/p5-ahe-blind.png)
>
> **What it says:** when the evolve agent predicts which tasks an edit will break, its "precision of 11.8% and regression-recall of 11.1%" are only about twice the random baselines of 5.6 and 5.4 percent. So "most upcoming regressions go unforeseen".
>
> **What it means:**
>
> Because AHE records a prediction for every edit, it can grade the agent's foresight, which Meta-Harness never measured. For fixes the agent is good: its fix predictions are right 33.7 percent of the time, against 6.5 percent for random guesses. For regressions it is almost blind.
>
> This matches the Meta-Harness log. In [its log](harness-inside-a-search-run.md#inside-a-search-run), the proposer explained each failure well after it happened, but six of its first seven candidates still regressed. Explaining the past is easier than predicting what an edit will break.

> [!DEFINITION] Precision and recall
> Say an agent predicts that an edit breaks 10 tasks, and 2 of them really break, out of 18 that broke in total. **Precision** is the share of its predictions that came true: 2 / 10 = 20 percent. **Recall** is the share of real breaks it predicted: 2 / 18 = 11 percent.

## Self-Harness (June 2026)

> [!PAPER] Zhang et al. (2026), Self-Harness · Abstract
> [![The abstract of Self-Harness, with an LLM-based agent improves its own operating harness, without relying on human engineers or stronger external agents, and the three stages Weakness Mining, Harness Proposal and Proposal Validation highlighted](/img/papers/meta-harness/p5-self-abstract.png)](/img/papers/meta-harness/p5-self-abstract.png)
>
> **What it says:** in Self-Harness, "an LLM-based agent improves its own operating harness, without relying on human engineers or stronger external agents". The loop has three stages: "Weakness Mining", "Harness Proposal" and "Proposal Validation".
>
> **What it means:**
>
> This is a direct answer to the one-proposer limit. In Meta-Harness, the proposer is always one frontier coding agent, whatever model does the tasks. In Self-Harness, the same model that does the tasks also proposes changes to its own harness. The paper uses three open-weight models: MiniMax M2.5, Qwen3.5-35B-A3B and GLM-5.
>
> The price of a weaker proposer is a smaller, more careful loop. Failures are first grouped by cause, edits must be "minimal", and the proposer sees grouped evidence instead of raw logs. On TerminalBench-2, held-out pass rates rise from 40.5 to 61.9 percent (MiniMax M2.5), 23.8 to 38.1 (Qwen3.5) and 42.9 to 57.1 (GLM-5).
>
> These use a 64-task subset, so they are not directly comparable with Table 7 of Meta-Harness. The paper also reports gains on SWE-bench Verified and AppWorld.

> [!PAPER] Zhang et al. (2026), Self-Harness · §3.4
> [![The acceptance rule of Self-Harness, with a candidate is accepted only if it improves at least one split without degrading the other, the rule with three conditions, and proposals that only trade off one split against the other are rejected highlighted](/img/papers/meta-harness/p5-self-rule.png)](/img/papers/meta-harness/p5-self-rule.png)
>
> **What it says:** "A candidate is accepted only if it improves at least one split without degrading the other." Candidates that "only trade off one split against the other are rejected", even if the total goes up.
>
> **What it means:**
>
> The tasks are split in two. The **held-in** split gives the traces that the proposer reads. The **held-out** split is never shown to the proposer; it only acts as a gate. An edit that helps held-in tasks but hurts held-out ones is probably fitting the tasks it studied, so it is thrown away.
>
> This is the guard against overfitting that Meta-Harness's TerminalBench-2 run did not have. One caution remains: the gate uses held-out scores to choose, so the held-out numbers also feel some winner's curse. The paper reports no third, untouched split.

The rule in symbols, with $$\Delta_{\text{in}}$$ and $$\Delta_{\text{ho}}$$ the change in the number of passed tasks on each split:

$$
\text{accept} \iff \Delta_{\text{in}} \ge 0, \quad \Delta_{\text{ho}} \ge 0, \quad \max(\Delta_{\text{in}}, \Delta_{\text{ho}}) > 0
$$

Read it as three tests. Neither split may get worse. At least one must get better. A candidate with $$(+3, 0)$$ passes. A candidate with $$(+5, -1)$$ fails, even though it gains 4 tasks in total. 

A candidate with $$(0, 0)$$ fails, because neither group gains. It may still have fixed some tasks and broken as many others, because the rule looks at totals only.

### The acceptance rule in code

**Method 1** is the rule for one candidate. **Method 2** applies it to whole arrays with `numpy`. We check both on every pair of changes from -2 to +2, then use the rule on 12 small prompt harnesses. They sort movie reviews into positive and negative with a 0.5B model ([our run](part-5-limits-and-what-came-after.md#our-own-small-figure-7-code)). The current harness is `A-zero`; the search set plays held-in and our 60 held-out reviews play held-out.

```python
def accept(d_in, d_ho):
    """Method 1: the rule of Self-Harness, Section 3.4, for one candidate (pass-count changes)."""
    return d_in >= 0 and d_ho >= 0 and max(d_in, d_ho) > 0


def accept_np(d_in, d_ho):
    """Method 2: the same rule on whole arrays with numpy."""
    d_in, d_ho = np.asarray(d_in), np.asarray(d_ho)
    return (d_in >= 0) & (d_ho >= 0) & (np.maximum(d_in, d_ho) > 0)
```

```text
rule checked on all 25 pairs of changes from -2 to +2: both methods agree: True
examples: (+3, 0) -> True, (+5, -1) -> False, (0, 0) -> False
current harness: A-zero (search 50/60, held-out 52/60)
  A-4shot-s1     d_in  +5  d_ho  +5  -> accept
  A-4shot-s2     d_in  +4  d_ho  +5  -> accept
  A-4shot-s3     d_in  +4  d_ho  -1  -> reject
  A-4shot-s4     d_in  +3  d_ho  +2  -> accept
  A-4shot-s5     d_in  +6  d_ho  +4  -> accept
  B-zero         d_in -10  d_ho -11  -> reject
  B-4shot-s1     d_in  -2  d_ho  +0  -> reject
  B-4shot-s2     d_in  -2  d_ho  -3  -> reject
  B-4shot-s3     d_in  +0  d_ho  -1  -> reject
  B-4shot-s4     d_in  +0  d_ho  -5  -> reject
  B-4shot-s5     d_in  -4  d_ho  -8  -> reject
accepted 4 of 11
largest accepted gain: A-4shot-s1: test 91.3% (current harness 87.3%)
```

The gate does its job on the clear cases. It rejects `A-4shot-s3`, which gained 4 search reviews but lost 1 held-out review.

Self-Harness merges the accepted edits into one harness. Prompts with different examples cannot be merged, so here we add our own rule: we keep the accepted one with the largest total gain. Two candidates tie at +10 reviews; we break the tie by the larger held-out gain, which picks `A-4shot-s1`. It scores 91.3 percent on the test set, up from 87.3 for the current harness. Here the stricter rule chose a better test harness than the best search score did (90.0 percent). With 12 candidates and 60 reviews per split, this is one small example, not a general result.

## Recursive Harness Self-Improvement (July 2026)

> [!PAPER] Lee et al. (2026), Recursive Harness Self-Improvement · Abstract
> [![The abstract of Recursive Harness Self-Improvement, with represents the harness as a prompt-level specification of the agent loop, pairwise feedback over its own revision history, and reducing inference cost by up to 60% highlighted](/img/papers/meta-harness/p5-rhi-abstract.png)](/img/papers/meta-harness/p5-rhi-abstract.png)
>
> **What it says:** RHI "represents the harness as a prompt-level specification of the agent loop" and refines it with "pairwise feedback over its own revision history". On 30 synthetic machine-learning research tasks, a few iterations beat the matching maximum reasoning-effort setting while "reducing inference cost by up to 60%".
>
> **What it means:**
>
> RHI targets the cost limit. Its tasks have no single right answer: the output is a whole code repository. So a judge model compares two outputs and says which is better. RHI compares the new harness only with the one before it, and keeps a history of these verdicts to steer the next edit.
>
> Its harness is text, not code: the roles of the agents, what they pass to each other, and the order of their steps. The authors also report a limit of their own (their §6.1). RHI on a weaker model does not reliably close the gap to a stronger model.

> [!DEFINITION] Pairwise judgment
> A judge looks at two outputs and says which is better, or that they are equal. Here the judge is another language model, and no output gets a score. It works for tasks where no test can mark an answer right or wrong, such as a research report.

> [!PAPER] Lee et al. (2026), Recursive Harness Self-Improvement · §3.1
> [![A passage of the RHI paper, with Meta-Harness is better viewed as optimizing the finite-candidate approximation in Equation (2) highlighted](/img/papers/meta-harness/p5-rhi-mh-a.png)](/img/papers/meta-harness/p5-rhi-mh-a.png)
> [![The continuation, with it therefore does not instantiate Equation (3), whose comparator is only the immediately previous harness highlighted](/img/papers/meta-harness/p5-rhi-mh.png)](/img/papers/meta-harness/p5-rhi-mh.png)
> [![Table 1 of the RHI paper: per-iteration cost. The ideal objective needs M traces and M choose 2 pairs, finite-population search needs m traces and m choose 2 pairs, and trajectory-local RHI needs 1 trace and 1 pair](/img/papers/meta-harness/p5-rhi-cost.png)](/img/papers/meta-harness/p5-rhi-cost.png)
>
> **What it says:** "Meta-Harness is better viewed as optimizing the finite-candidate approximation in Equation (2)": it keeps a population and lets the proposer read any earlier candidate. RHI instead compares only with "the immediately previous harness". Its Table 1 counts the cost per step: $$m$$ traces and $$\binom{m}{2}$$ pairs for a population of $$m$$, against 1 trace and 1 pair for RHI.
>
> **What it means:**
>
> The RHI authors place Meta-Harness in a family of population methods. All of them score many candidates and keep the best, which is a broad search, but heavy when each candidate is a long agent run. RHI gives up the population to pay for one new run and one comparison per step.
>
> The cost table counts pairwise comparisons, which RHI needs because it has no scores. Meta-Harness has scores, so it does not compare pairs; its bill is the $$m$$ evaluations. The table still shows the main trade: a population buys a broad search, and a chain of single steps buys a cheap one.

The number of pairs among $$m$$ outputs is $$\binom{m}{2} = m(m-1)/2$$: each of the $$m$$ outputs meets the $$m-1$$ others, and each pair is counted twice. **Method 1** counts the pairs one by one; **Method 2** uses `math.comb`.

```python
def pairs_by_hand(m):
    """Method 1: count the pairwise comparisons in a population of m outputs, one by one."""
    c = 0
    for i in range(m):
        for j in range(i + 1, m):
            c += 1
    return c
```

```text
  population   2:     1 pairs by hand,     1 with math.comb, trajectory-local: 1 pair
  population  10:    45 pairs by hand,    45 with math.comb, trajectory-local: 1 pair
  population  40:   780 pairs by hand,   780 with math.comb, trajectory-local: 1 pair
  population 109:  5886 pairs by hand,  5886 with math.comb, trajectory-local: 1 pair
```

Comparing all 109 candidates of the math search in pairs would take 5,886 judgments. Meta-Harness does not pay this, because it has scores. RHI takes one judgment per task and step.

The "up to 60%" in the abstract is another saving: it is the cost of running the finished harness. It holds for one model, Opus 4.8, against its most expensive setting.

## Rethinking the Evaluation of Harness Evolution (July 2026)

> [!PAPER] Wang et al. (2026), Rethinking the Evaluation of Harness Evolution for Agents · Abstract
> [![The abstract of the Rethinking paper, with violating the standard separation between training and test data, fails to outperform test-time scaling, and exhibits limited generalization highlighted](/img/papers/meta-harness/p5-rethink-abstract.png)](/img/papers/meta-harness/p5-rethink-abstract.png)
> [![Table 3 of the Rethinking paper: on Terminal-Bench 2.1 with disjoint search and evaluation tasks, the initial harness and the evolved harness both average 63.2 percent](/img/papers/meta-harness/p5-rethink-table3.png)](/img/papers/meta-harness/p5-rethink-table3.png)
>
> **What it says:** earlier harness-evolution papers search on the same benchmark they report on, "violating the standard separation between training and test data". Under matched budgets, harness evolution "fails to outperform" plain test-time scaling and "exhibits limited generalization". On disjoint tasks (Table 3), the average stays at 63.2 percent before and after evolution.
>
> **What it means:**
>
> This paper tests two weak points directly. First, it gives other methods the same budget. One runs the agent several times and keeps a good answer; one lets it revise its own answer. On Terminal-Bench 2.1 those plain uses of compute did as well or better. Second, it splits the 89 tasks into 45 for search, 10 for choosing, and 34 for the test. 
>
> On the 34 unseen tasks, the evolved harness gains 1.2 points with Opus 4.6, nothing with GPT-5.4, and loses 1.4 with GPT-5.4 mini. The printed averages are both 63.2; from the three printed scores the first one comes out as 63.3.
>
> Read the limits of this result too. The harness evolution they test is AHE with its explore agent turned off, not Meta-Harness itself, with a budget of five rounds. The same paper also adapts a harness to each single task, and that gave clear gains on long-horizon games such as ARC-AGI-3 and EdgeBench. So the fair summary is not "harness search does not work". It is: on Terminal-Bench, report a held-out split and a matched-budget baseline, or the gain may be search on the test.

> [!DEFINITION] Test-time scaling
> Spending more computation on each task when it is solved, instead of on a better model or harness. **Parallel sampling** runs the agent several times and keeps the best answer. **Sequential refinement** lets the agent read its last attempt and try again.

## Harness-Zero (September 2026)

> [!PAPER] Ye et al. (2026), Harness-Zero · Abstract
> [![The abstract of Harness-Zero, with agent harness distillation, transferring the behaviors it induces into model weights, macro-average task success from 23.3% to 44.3%, and even exceeding the 41.7% it reaches with that harness still attached highlighted](/img/papers/meta-harness/p5-hzero-abstract.png)](/img/papers/meta-harness/p5-hzero-abstract.png)
>
> **What it says:** Harness-Zero studies "agent harness distillation": it uses an optimized harness during training and transfers "the behaviors it induces into model weights". With the special harness removed, the model's "macro-average task success" rises "from 23.3% to 44.3%", "even exceeding the 41.7% it reaches with that harness still attached".
>
> **What it means:**
>
> This follows the idea of §5 to develop harness and weights together. A harness found by search helps only while it runs around the model. Harness-Zero first evolves a harness for each kind of task. The student model then works with a minimal harness, a single Bash tool. A second, stronger agent knows the evolved harness and corrects the student's actions before they run. 
>
> The student is fine-tuned on these corrected runs, once for each kind of task. Later it works without the helper.
>
> The base model is Qwen3.5-9B, tested on spreadsheets, multi-app tool use and USPTO chemistry. The evolved harness does not come from Meta-Harness itself but from the authors' own skill-guided loop. The paper names Meta-Harness as one method that can play this role. On USPTO the distilled model (30.0 percent) still trails the model with the harness attached (38.0). So in this test the transfer worked less well where the task needs much chemistry.

> [!DEFINITION] Distillation (fine-tuning on demonstrations)
> Training a model to copy good behaviour that something else produced. Here the "teacher" is the stronger agent that knows the evolved harness and corrects the student. The student learns from the corrected runs, so it can act in a similar way without help.

> [!TAKEAWAYS] Key takeaways
> - **AHE** adds a prediction to every edit. Of its predicted fixes, 33.7% came true. It foresaw only 11.1% of the tasks that broke.
> - **Self-Harness** lets the task model improve its own harness. It keeps an edit only if neither held-in nor held-out tasks get worse.
> - **RHI** needs one run and one pairwise judgment per step, where a population of 40 has 780 pairs.
> - **The Rethinking paper** found no average gain on 34 unseen Terminal-Bench tasks: 63.2% before and after. Long games did gain.
> - **Harness-Zero** moves the gains of a harness into the weights, from 23.3% to 44.3% with a minimal harness.

## Check yourself

<details><summary>An edit gives +5 held-in tasks and −1 held-out task. What does Self-Harness do, and why?</summary>

It rejects the edit. The gain is on tasks that the proposer has read about, and the loss is on tasks it has not seen. That looks like overfitting.

</details>

<details><summary>Does the Rethinking paper show that Meta-Harness does not work?</summary>

No. It tested another harness search (AHE, without its explore agent). It shows that on this benchmark a claim needs unseen tasks and a baseline with the same budget.

</details>

**Try it yourself.** Use the acceptance rule on the changes $$(0, +2)$$, $$(-1, +6)$$ and $$(+1, +1)$$. (Answer: accept, reject, accept.)

Next: [Part 6](part-6-build-it-from-scratch.md) builds the whole loop on a laptop.

## The paper and the code

[Paper (arXiv 2603.28052)](https://arxiv.org/abs/2603.28052) · [Project page](https://yoonholee.com/meta-harness/) · [Our scripts](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/meta-harness)
