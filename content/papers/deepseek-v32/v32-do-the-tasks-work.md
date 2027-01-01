---
title: "Do the Invented Tasks Work? Pass@k, Table 5 and Figure 5"
description: "How 100 tries decide which tasks stay, what four tries tell about a set of tasks, and whether practice in invented worlds helps elsewhere."
part: 9.3
covers: "§3.2.3 (pass@100), §4.3, Table 5, Figure 5"
date: 2027-01-01
tags: [deepseek, agents, reinforcement-learning, swe-bench, llm]
---

A teacher writes a new exam and asks: is it any good? She gives it to a hundred students. If nobody passes, the exam may be broken. If everybody passes, it teaches nothing. And if students pass it but still fail in real life, it was the wrong exam.

The paper asks these three questions about its [invented tasks](v32-trip-planning-task.md).

## One pass in a hundred tries {§3.2.3}

> [!PAPER] · §3.2.3 · page 11
> [![Only tasks with a non-zero pass@100 are kept](/img/papers/deepseek-v32/p9-pass100.png)](/img/papers/deepseek-v32/p9-pass100.png)
>
> **What it says:** They "retain only instances with non-zero pass@100, resulting in 1,827 environments and their corresponding tasks (4,417 in total)".
>
> **What it means:**
>
> Think of 100 tries at each task. If none passes, throw the task away. Perhaps the task is impossible, or perhaps the checker has a mistake. In both cases it gives no reward and teaches nothing, like the group of failed tries in [the cold start](v32-cold-start.md#a-group-needs-one-good-try).
>
> The paper does not describe the details, such as which model made the tries or if there were exactly 100.

> [!DEFINITION] Pass@k
> The chance that **at least one** of $$k$$ tries passes. Pass@1 is the usual score. [The R1 series](/papers/deepseek-r1/r1-pass-at-k-voting-and-table-4) uses it for maths problems.

If one try passes with chance $$p$$, and the tries do not influence each other, all $$k$$ fail with chance $$(1-p)^k$$. So:

$$
\text{pass@}k = 1 - (1-p)^k
$$

Work it out for a hard task with $$p = 1\%$$ and $$k = 100$$: $$0.99^{100} = 0.366$$, so pass@100 is 63.4%.

What does this 63.4% count? Imagine that you repeat the **whole** experiment, 100 tries each time, again and again. In about 63 of 100 experiments at least one try passes, and the task stays. In the other 37 it is thrown away by bad luck.

<figure class="fig"><svg viewBox="0 0 720 320" role="img" aria-label="The chance to keep a task: 1 percent at a pass rate of 0.01 percent, 9.5 percent at 0.1 percent, 63 percent at 1 percent, 95 percent at 3 percent."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">The task is kept if 1 try in 100 passes</text><line class="grid" x1="56" y1="264.0" x2="680" y2="264.0"/><text class="t-tick" x="48.0" y="268.0" text-anchor="end">0%</text><line class="grid" x1="56" y1="209.0" x2="680" y2="209.0"/><text class="t-tick" x="48.0" y="213.0" text-anchor="end">25%</text><line class="grid" x1="56" y1="154.0" x2="680" y2="154.0"/><text class="t-tick" x="48.0" y="158.0" text-anchor="end">50%</text><line class="grid" x1="56" y1="99.0" x2="680" y2="99.0"/><text class="t-tick" x="48.0" y="103.0" text-anchor="end">75%</text><line class="grid" x1="56" y1="44.0" x2="680" y2="44.0"/><text class="t-tick" x="48.0" y="48.0" text-anchor="end">100%</text><text class="t-tick" x="56.0" y="284.0" text-anchor="middle">0.01%</text><text class="t-tick" x="264.0" y="284.0" text-anchor="middle">0.1%</text><text class="t-tick" x="472.0" y="284.0" text-anchor="middle">1%</text><text class="t-tick" x="680.0" y="284.0" text-anchor="middle">10%</text><polyline class="l1" points="56.0,261.8 66.4,261.5 76.8,261.2 87.2,260.9 97.6,260.5 108.0,260.1 118.4,259.7 128.8,259.1 139.2,258.5 149.6,257.9 160.0,257.2 170.4,256.3 180.8,255.4 191.2,254.4 201.6,253.2 212.0,252.0 222.4,250.5 232.8,249.0 243.2,247.2 253.6,245.2 264.0,243.1 274.4,240.6 284.8,238.0 295.2,235.0 305.6,231.7 316.0,228.1 326.4,224.2 336.8,219.8 347.2,215.1 357.6,209.9 368.0,204.3 378.4,198.2 388.8,191.6 399.2,184.6 409.6,177.1 420.0,169.2 430.4,160.8 440.8,152.1 451.2,143.1 461.6,133.9 472.0,124.5 482.4,115.2 492.8,106.0 503.2,97.0 513.6,88.5 524.0,80.6 534.4,73.3 544.8,66.9 555.2,61.3 565.6,56.6 576.0,52.8 586.4,49.9 596.8,47.8 607.2,46.3 617.6,45.3 628.0,44.7 638.4,44.3 648.8,44.1 659.2,44.1 669.6,44.0 680.0,44.0"/><line class="axis" x1="56" y1="264" x2="680" y2="264"/><text class="t-tick" x="368.0" y="308.0" text-anchor="middle">chance that one try passes</text><circle class="s2 ring" cx="264.0" cy="243.1" r="6"/><text class="t-strong" x="276.0" y="259.1" text-anchor="start">9.5%</text><circle class="s2 ring" cx="472.0" cy="124.5" r="6"/><text class="t-strong" x="484.0" y="140.5" text-anchor="start">63.4%</text><circle class="s2 ring" cx="571.2" cy="54.5" r="6"/><text class="t-strong" x="583.2" y="70.5" text-anchor="start">95.2%</text></svg><figcaption>Impossible tasks never stay. Tasks with a 3% chance almost always stay. In between, luck decides.</figcaption></figure>

What this filter can do, and what it cannot:

- **It removes impossible tasks.** With $$p = 0$$, nothing passes.
- **It also removes some good, very hard tasks.** At $$p = 0.1\%$$, only 9.5% of them stay.
- **It does not remove easy tasks.** A task that always passes stays too.
- **It does not see a fooled checker.** If a wrong plan passes by mistake, the task looks solvable. It stays, and it teaches the trick.

### Two filters that pull in opposite directions

On [the first page of this part](part-9-practice-tasks-for-agents.md#why-must-all-the-tries-be-wrong), every failed try was good news. Here it is bad news:

| Task | It stays if | The filter removes |
|---|---|---|
| a search question about facts | the answer is right and **all** of a few tries fail | what is too easy |
| a general task | **at least one** of 100 tries passes | what looks impossible |

The best practice lies between the two. And remember: "no try passed" is not a proof that the task is impossible.

## Are the tasks hard enough? {§4.3}

> [!PAPER] · §4.3 · page 15
> [![The two questions of the experiment](/img/papers/deepseek-v32/p9-two-questions.png)](/img/papers/deepseek-v32/p9-two-questions.png)
>
> **What it says:** "First, are synthetic tasks sufficiently challenging for reinforcement learning? Second, how well do these synthetic tasks generalize?"
>
> **What it means:**
>
> "Synthetic" means invented. To "generalize" means that the skill also works elsewhere. For the first question, they took 50 general tasks at random and gave them to four models.

> [!PAPER] · Table 5 · page 16
> [![Table 5: pass@1, pass@2 and pass@4 of four models on the general tasks](/img/papers/deepseek-v32/p9-table5.png)](/img/papers/deepseek-v32/p9-table5.png)
>
> **What it says:** At one try, V3.2-Exp passes 12% and GPT-5-Thinking 62%. With four tries they pass 26% and 82%.
>
> **What it means:**
>
> The tasks are not too easy: even the best model fails 38 of 100 first tries. They are not impossible either. The model that helped to build these worlds passes only 12%. So you can build an exam that you cannot pass yourself, if a checker tells you what is right.
>
> Keep the size in mind. If 50 tasks are tried once each, a score of 62% can be off by about 13 points by luck alone. More tries for each task make this smaller, but 50 tasks stay a small sample.

## What more tries tell us

Here is a small puzzle in Table 5. GPT-5 passes 62% at one try. If you allow four tries, the formula says $$1 - 0.38^4 = 97.9\%$$. The paper measured 82%. Where are the missing 16 points?

Look at two small sets of tasks first. Which one gains more from a second try?

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="Two sets of 10 tasks, both with a score of 50 percent on one try. In the first set every task is a coin flip, and two tries solve 75 percent. In the second, half are always solved and half never, and two tries still solve 50 percent."><text class="sk-t sk-c1 sk-b" x="150" y="34" font-size="22" text-anchor="middle">ten coin flips</text><text class="sk-t sk-c2 sk-b" x="450" y="34" font-size="22" text-anchor="middle">five easy, five hard</text><path class="sk-l0 sk-dash" d="M298.4 13 C302 75.7, 300.6 137.1, 298.8 321 M299.6 13.9 C300.4 121.4, 301.7 229, 300 321.4"/><circle class="sk-f1" cx="38" cy="90" r="21"/><path class="sk-l1" d="M47.8 71 C51.6 72.9, 54.4 78.2, 56.1 82.2 C57.7 86.3, 58.9 91.1, 57.8 95.3 C56.6 99.6, 53.2 105, 49.3 107.7 C45.5 110.5, 39 112.4, 34.6 111.8 C30.2 111.2, 25.5 107.7, 23 104.3 C20.4 100.9, 19.5 96, 19.2 91.5 C18.9 87.1, 18.8 81.1, 21.1 77.6 C23.3 74, 27.8 70.6, 32.8 70 C37.7 69.5, 47 72.8, 50.6 74.3 C54.1 75.8, 54 78.7, 54 79.1 M43.2 70 C47.1 71.2, 51.1 75.7, 53.8 79.6 C56.4 83.4, 59.9 88.9, 59.2 93.1 C58.6 97.2, 53.2 101.6, 49.9 104.6 C46.6 107.6, 43.1 111, 39.2 111.1 C35.3 111.2, 29.5 108.4, 26.3 105.4 C23.1 102.5, 21.1 97.7, 20.1 93.3 C19.2 88.8, 18.9 82.4, 20.7 78.6 C22.5 74.8, 26.9 72, 30.9 70.6 C34.8 69.2, 42.1 70.5, 44.1 70.2 C46.1 69.8, 43.3 68.3, 42.9 68.5"/><text class="sk-t sk-b" x="38" y="97.14" font-size="21" text-anchor="middle">½</text><circle class="sk-f3" cx="338" cy="90" r="21"/><path class="sk-l3" d="M341.1 69 C345.1 69.6, 350.9 72.5, 353.8 76 C356.8 79.6, 359 85.5, 358.9 90.2 C358.7 94.9, 355.8 100.7, 352.9 104.3 C350.1 107.8, 345.9 110.4, 341.6 111.3 C337.4 112.1, 330.8 111.7, 327.1 109.5 C323.5 107.2, 320.6 102.4, 319.5 98 C318.3 93.6, 318.8 87.5, 320.3 83 C321.7 78.5, 323.9 73.4, 328.1 71.2 C332.3 69, 342.1 69.8, 345.3 69.7 C348.6 69.5, 348 70.1, 347.7 70.5 M342.2 69.7 C346.4 70.5, 351.2 73.6, 353.9 76.9 C356.6 80.2, 358.3 85.2, 358.1 89.7 C357.9 94.2, 355.4 100.4, 352.6 103.7 C349.8 107.1, 345.4 108.8, 341.5 109.8 C337.6 110.8, 332.7 111.4, 329.3 109.6 C325.9 107.9, 323 103.5, 321.1 99.3 C319.1 95.1, 316.7 88.8, 317.6 84.3 C318.4 79.8, 322 74.9, 326.1 72.3 C330.1 69.8, 339.4 69.4, 341.9 69 C344.4 68.7, 341.3 70.4, 341 70.4"/><text class="sk-t sk-b" x="338" y="97.14" font-size="21" text-anchor="middle">1</text><circle class="sk-f1" cx="94" cy="90" r="21"/><path class="sk-l1" d="M92.3 68.7 C96.2 68, 100.8 70.3, 104.1 73 C107.4 75.7, 111 80.5, 112.2 84.9 C113.4 89.3, 113 95.5, 111.3 99.5 C109.7 103.6, 106.1 107.1, 102.2 109 C98.3 110.9, 92.3 112.2, 88.1 111 C84 109.8, 79.5 105.5, 77.3 101.8 C75 98.2, 74.3 93.8, 74.8 89.2 C75.3 84.5, 77 77.4, 80.2 74 C83.4 70.5, 91.5 69.5, 93.9 68.5 C96.4 67.4, 95 67.2, 94.9 67.7 M93.7 66.7 C97.6 66.1, 103.2 68, 106.3 71.3 C109.4 74.6, 111.7 81.7, 112.5 86.3 C113.3 91, 113 95.1, 110.9 99.2 C108.7 103.4, 103.4 109.4, 99.7 111.2 C96 113, 92.2 111.6, 88.6 110 C85.1 108.5, 80.9 105.7, 78.5 101.8 C76.2 98, 73.9 91.6, 74.3 87 C74.7 82.5, 77.9 77.7, 80.9 74.6 C83.9 71.5, 90 69.3, 92.4 68.5 C94.7 67.7, 94.7 69.3, 95.1 69.6"/><text class="sk-t sk-b" x="94" y="97.14" font-size="21" text-anchor="middle">½</text><circle class="sk-f3" cx="394" cy="90" r="21"/><path class="sk-l3" d="M387.6 70.1 C391.1 68.1, 396 68, 399.7 69.2 C403.5 70.5, 407.7 73.6, 410.1 77.8 C412.6 81.9, 414.8 89.1, 414.5 94 C414.2 98.9, 411.4 104.1, 408.3 107.3 C405.2 110.4, 400 113.1, 395.7 113 C391.5 113, 386 109.8, 382.5 106.9 C379.1 104, 375.7 100, 374.9 95.6 C374.1 91.2, 374.6 84.7, 377.5 80.2 C380.4 75.7, 389.2 70.3, 392.5 68.5 C395.9 66.8, 397.7 69.2, 397.6 69.6 M389.3 67.6 C393.2 66.1, 398.3 66.9, 402.4 69.4 C406.4 72, 411.9 78.3, 413.6 83 C415.3 87.7, 414.1 93.3, 412.6 97.6 C411.2 101.9, 408.5 106, 405 108.6 C401.6 111.2, 396.2 113.9, 392.1 113.2 C388 112.4, 383.3 108, 380.5 104.1 C377.7 100.2, 375.6 94.3, 375.5 89.9 C375.5 85.4, 377.7 81, 380.1 77.4 C382.5 73.9, 388.5 69.9, 390.1 68.6 C391.7 67.2, 390 69.3, 389.9 69.4"/><text class="sk-t sk-b" x="394" y="97.14" font-size="21" text-anchor="middle">1</text><circle class="sk-f1" cx="150" cy="90" r="21"/><path class="sk-l1" d="M157.9 72.6 C161.9 74, 166.4 77, 168.2 80.8 C170 84.6, 169.8 91.2, 168.7 95.3 C167.6 99.4, 165 102.9, 161.7 105.4 C158.3 107.8, 152.7 110.3, 148.6 110.1 C144.4 109.9, 140 107.2, 136.9 104.2 C133.8 101.1, 130.7 96.3, 130.2 91.9 C129.6 87.5, 131.4 81.3, 133.7 77.7 C136.1 74.1, 139.6 71.2, 144.2 70.5 C148.7 69.9, 158 73, 161 73.9 C164.1 74.7, 162.6 75.7, 162.4 75.8 M144.3 71.2 C148.2 69.6, 153.7 68.6, 157.5 70.3 C161.3 71.9, 164.8 77.3, 166.9 81 C169 84.6, 170.6 88.3, 169.9 92.1 C169.2 95.9, 165.8 100.8, 162.7 103.8 C159.7 106.8, 155.7 110, 151.7 110.1 C147.7 110.2, 142.5 107.2, 138.9 104.3 C135.3 101.3, 131.1 96.1, 130 92.3 C129 88.6, 130.1 85.2, 132.4 81.7 C134.8 78.3, 142 73.1, 143.9 71.4 C145.9 69.8, 144.1 71.5, 144.1 71.9"/><text class="sk-t sk-b" x="150" y="97.14" font-size="21" text-anchor="middle">½</text><circle class="sk-f3" cx="450" cy="90" r="21"/><path class="sk-l3" d="M453.3 71 C457.5 71.5, 463 74.4, 465.8 77.3 C468.5 80.2, 469.7 84.2, 469.6 88.4 C469.5 92.5, 467.8 98.5, 465.1 102 C462.4 105.5, 457.4 108.6, 453.4 109.4 C449.4 110.1, 445 108.6, 441.2 106.7 C437.4 104.8, 432.4 101.9, 430.6 97.9 C428.9 93.9, 429.4 86.9, 430.9 82.9 C432.4 78.9, 435.5 75.9, 439.6 74 C443.7 72, 452.6 71.7, 455.5 71.4 C458.4 71.1, 457.1 71.9, 456.9 72 M440.1 73.2 C443.4 70.8, 449.2 68.7, 453.1 69.6 C457.1 70.4, 460.8 74.9, 463.7 78.4 C466.6 81.8, 470.5 86.2, 470.6 90.5 C470.7 94.7, 467.2 100.7, 464.1 103.8 C461 106.8, 455.7 107.9, 452 108.8 C448.2 109.6, 444.8 110.6, 441.6 108.8 C438.3 107.1, 433.9 102.6, 432.4 98.1 C430.9 93.6, 431.5 85.9, 432.5 81.7 C433.6 77.4, 437.6 74, 438.7 72.6 C439.8 71.1, 438.5 72.6, 439.2 72.8"/><text class="sk-t sk-b" x="450" y="97.14" font-size="21" text-anchor="middle">1</text><circle class="sk-f1" cx="206" cy="90" r="21"/><path class="sk-l1" d="M202.2 70.9 C206 70.2, 212.1 70.4, 215.9 72.5 C219.7 74.6, 223.6 79.4, 224.9 83.5 C226.1 87.7, 224.8 93.6, 223.3 97.5 C221.9 101.4, 219.6 104.9, 216.1 107 C212.6 109.1, 206.5 110.7, 202.3 110.1 C198.1 109.5, 193.6 107, 190.8 103.4 C188 99.9, 185.5 93.1, 185.7 88.7 C185.8 84.2, 188.8 79.6, 191.8 76.6 C194.9 73.6, 201.5 71.8, 203.7 70.6 C206 69.5, 205.6 69.6, 205.6 69.7 M212.8 72.5 C216.2 73.7, 220.1 76.6, 222.3 80.5 C224.5 84.5, 226.5 92.1, 226 96.2 C225.4 100.3, 222.4 102.9, 219.1 105.2 C215.8 107.5, 210.7 110, 206.1 110.1 C201.4 110.3, 194.2 108.7, 191.1 105.9 C188 103, 188.1 97.5, 187.7 93 C187.3 88.6, 186.6 83.2, 188.6 79.3 C190.6 75.3, 195.5 70.7, 199.7 69.3 C203.8 67.9, 211.2 70.8, 213.5 71.1 C215.9 71.4, 214.1 70.6, 213.9 71.1"/><text class="sk-t sk-b" x="206" y="97.14" font-size="21" text-anchor="middle">½</text><circle class="sk-f3" cx="506" cy="90" r="21"/><path class="sk-l3" d="M497.6 70.3 C501.3 68.3, 507.3 69.8, 511.4 71.3 C515.6 72.8, 520.1 75.6, 522.6 79.1 C525.1 82.6, 526.7 88, 526.3 92.3 C525.8 96.7, 522.9 102.4, 519.8 105.3 C516.7 108.2, 512 109.6, 507.7 109.6 C503.4 109.7, 497.7 108.4, 494 105.9 C490.4 103.4, 487.1 98.9, 486 94.6 C484.8 90.4, 484.8 84.4, 487.1 80.5 C489.4 76.6, 497.1 73.2, 499.8 71.3 C502.5 69.5, 503.2 69.2, 503.3 69.3 M511.8 68.7 C516.1 69.6, 520.5 74.3, 522.7 77.8 C525 81.4, 525.3 85.3, 525.2 89.8 C525.1 94.3, 524.8 101.5, 522 104.8 C519.2 108, 513.1 108.8, 508.4 109.2 C503.7 109.5, 497.3 109.2, 494 106.9 C490.6 104.7, 489.3 99.9, 488.4 95.6 C487.4 91.4, 486.8 85.5, 488.5 81.4 C490.1 77.2, 494.2 72.6, 498.1 70.6 C501.9 68.7, 509.1 69.9, 511.4 69.7 C513.8 69.5, 512.2 69.2, 512.2 69.5"/><text class="sk-t sk-b" x="506" y="97.14" font-size="21" text-anchor="middle">1</text><circle class="sk-f1" cx="262" cy="90" r="21"/><path class="sk-l1" d="M270.1 70 C274 71.3, 278.4 76.6, 280.3 80.6 C282.3 84.5, 282.9 89.3, 281.8 93.7 C280.8 98.1, 277.6 104.2, 274 107.1 C270.4 109.9, 264.6 110.9, 260.3 110.7 C256.1 110.5, 251.5 108.7, 248.6 105.7 C245.8 102.6, 244.1 96.9, 243.3 92.4 C242.6 87.9, 242.2 82.3, 244.2 78.7 C246.2 75.1, 251 72.2, 255.6 71 C260.2 69.8, 268.5 70.5, 271.6 71.3 C274.8 72.1, 274.7 75.2, 274.5 75.6 M263.4 68.6 C267.4 68.7, 272.1 72.5, 275.4 75.5 C278.7 78.4, 282.9 82.4, 283.2 86.6 C283.5 90.7, 280 96.5, 277.2 100.6 C274.5 104.7, 270.7 109.8, 266.7 110.9 C262.7 112.1, 256.7 109.7, 253.1 107.5 C249.6 105.4, 247.5 102.1, 245.5 98.1 C243.6 94.2, 240.9 88, 241.6 83.8 C242.2 79.5, 246 75, 249.4 72.5 C252.8 70, 259.6 69.6, 261.9 68.9 C264.1 68.2, 262.9 67.7, 263 68.4"/><text class="sk-t sk-b" x="262" y="97.14" font-size="21" text-anchor="middle">½</text><circle class="sk-f3" cx="562" cy="90" r="21"/><path class="sk-l3" d="M563.3 68.5 C567.3 68.6, 572.3 71.4, 575.5 74.8 C578.7 78.2, 582.2 83.9, 582.5 88.7 C582.8 93.5, 579.8 99.9, 577.3 103.4 C574.8 106.9, 571.4 108.9, 567.3 109.7 C563.3 110.5, 557 110, 553.1 108.2 C549.2 106.3, 545.6 102.6, 544 98.6 C542.5 94.6, 542.6 88.5, 543.8 84.2 C545 79.8, 547.7 75.2, 551.1 72.5 C554.5 69.9, 561.9 68.8, 564.4 68.5 C566.8 68.2, 565.9 70.1, 565.8 70.6 M559 69.2 C562.5 68.4, 567.9 71.1, 571.6 73.4 C575.4 75.8, 580 79, 581.3 83.3 C582.6 87.7, 580.8 95.1, 579.3 99.4 C577.8 103.6, 575.9 106.9, 572.1 108.8 C568.3 110.7, 560.7 111.8, 556.5 111 C552.4 110.1, 549.6 107.3, 547.2 103.7 C544.9 100.2, 542.3 94.5, 542.5 89.7 C542.7 84.9, 545.5 78.4, 548.4 74.9 C551.2 71.4, 557.5 69.2, 559.6 68.6 C561.7 68, 560.9 70.7, 561 71.1"/><text class="sk-t sk-b" x="562" y="97.14" font-size="21" text-anchor="middle">1</text><circle class="sk-f1" cx="38" cy="152" r="21"/><path class="sk-l1" d="M34.4 130.6 C38.3 129.8, 43.8 131.8, 47.7 134.3 C51.5 136.8, 55.9 141.7, 57.5 145.7 C59.2 149.7, 59.2 154.1, 57.5 158.4 C55.9 162.6, 51.6 168.7, 47.7 171.2 C43.9 173.7, 38.5 174.2, 34.2 173.4 C30 172.5, 24.8 169.7, 22.2 166.2 C19.6 162.7, 18.5 157, 18.8 152.3 C19 147.5, 19.6 141.2, 23.5 137.5 C27.4 133.9, 37.8 131, 41.9 130.3 C46 129.7, 48.3 133.2, 48 133.8 M33.9 132.3 C38 131.2, 43.4 132.2, 46.9 133.9 C50.4 135.5, 53.2 138.4, 54.9 142.2 C56.5 146, 57.6 152.2, 56.8 156.5 C56 160.8, 53.5 165.4, 50 168.1 C46.5 170.8, 40.2 172.6, 36.1 172.5 C32 172.4, 28.6 170.8, 25.4 167.8 C22.1 164.7, 17.5 159.1, 16.7 154.4 C15.9 149.7, 17.7 143.7, 20.5 139.7 C23.2 135.8, 31.5 132, 33.4 130.9 C35.3 129.8, 31.6 133, 31.8 133.2"/><text class="sk-t sk-b" x="38" y="159.14" font-size="21" text-anchor="middle">½</text><circle class="sk-fbad" cx="338" cy="152" r="21"/><path class="sk-lbad" d="M329.9 132.5 C333.3 130.4, 339.3 129.9, 343.1 131 C347 132.1, 350.4 135.3, 352.9 139 C355.4 142.6, 358.3 148.2, 358 152.9 C357.8 157.6, 354.4 163.7, 351.3 167 C348.3 170.3, 343.6 172.1, 339.7 172.7 C335.7 173.4, 331.2 173.2, 327.8 170.8 C324.4 168.4, 320.8 162.9, 319.3 158.4 C317.8 153.9, 316.7 148.5, 318.9 143.9 C321.2 139.3, 330.1 133.1, 333 130.9 C335.9 128.8, 336.5 130.4, 336.3 131 M329.6 134 C333.2 132.1, 338.3 131.9, 342.6 132.8 C346.9 133.7, 352.7 135.6, 355.3 139.3 C357.8 142.9, 358.5 149.9, 357.8 154.8 C357.2 159.6, 354.6 164.9, 351.6 168.2 C348.5 171.5, 343.6 174.6, 339.7 174.8 C335.7 175, 331.4 172.3, 327.9 169.4 C324.4 166.5, 320 161.5, 318.8 157.1 C317.5 152.7, 318.8 147.2, 320.3 143 C321.8 138.8, 326.4 133.3, 328 131.8 C329.6 130.3, 329.8 133.3, 330.1 133.8"/><text class="sk-t sk-b" x="338" y="159.14" font-size="21" text-anchor="middle">0</text><circle class="sk-f1" cx="94" cy="152" r="21"/><path class="sk-l1" d="M100.2 131.5 C103.9 132.8, 108.1 138.2, 110.2 142.3 C112.3 146.4, 113.4 151.9, 112.7 156.3 C112.1 160.6, 109.4 165.7, 106.3 168.5 C103.2 171.3, 98.6 173.1, 94.3 173.2 C90 173.3, 83.7 172.2, 80.4 169.2 C77.1 166.2, 74.9 159.6, 74.3 155 C73.7 150.4, 74.8 145.7, 76.9 141.8 C79 137.8, 82.7 133, 87 131.3 C91.3 129.7, 99.9 131.7, 102.7 131.9 C105.4 132.2, 103.5 132.3, 103.4 132.8 M102.3 131.8 C106.2 133.2, 112.3 138.1, 114 142.5 C115.7 147, 114.1 154, 112.6 158.5 C111 163, 108.7 167.1, 104.9 169.6 C101.1 172, 93.9 173.8, 89.6 173.3 C85.4 172.8, 81.7 170.2, 79.4 166.6 C77 163, 75.4 156.6, 75.5 151.8 C75.5 146.9, 77.7 140.9, 79.9 137.5 C82.1 134.1, 84.7 132.1, 88.5 131.2 C92.3 130.3, 100.1 131.7, 102.9 132.1 C105.6 132.5, 104.9 133.5, 104.9 133.8"/><text class="sk-t sk-b" x="94" y="159.14" font-size="21" text-anchor="middle">½</text><circle class="sk-fbad" cx="394" cy="152" r="21"/><path class="sk-lbad" d="M395.4 130.2 C399.3 130.2, 404.4 133.4, 407.4 136.5 C410.3 139.6, 412.8 144.1, 413.2 148.8 C413.5 153.5, 411.8 160.6, 409.5 164.5 C407.1 168.3, 403.1 170.8, 399 172 C395 173.1, 389 173.4, 385 171.6 C381 169.8, 377 165.4, 375.2 161.4 C373.5 157.3, 373.3 151.9, 374.5 147.6 C375.7 143.2, 379 138.3, 382.6 135.4 C386.2 132.5, 394 130.6, 396.2 130.1 C398.5 129.5, 396.2 131.4, 396.3 132 M401.4 130.8 C405.2 132, 409.6 135.5, 411.4 139.5 C413.2 143.6, 412.7 150.3, 412.1 155.3 C411.5 160.2, 410.8 166.4, 408 169.3 C405.2 172.2, 399.6 172.9, 395.3 172.7 C390.9 172.4, 385.3 171, 382 168 C378.8 165, 376.8 158.8, 375.8 154.6 C374.8 150.4, 374.4 146.6, 376.2 142.9 C378.1 139.2, 382.7 134.4, 386.8 132.3 C390.9 130.2, 398.7 130.4, 400.9 130.3 C403.1 130.2, 400.4 131.2, 399.9 131.8"/><text class="sk-t sk-b" x="394" y="159.14" font-size="21" text-anchor="middle">0</text><circle class="sk-f1" cx="150" cy="152" r="21"/><path class="sk-l1" d="M146.6 130.6 C150.7 129.3, 155.9 129.7, 159.5 131.9 C163 134, 166.3 139, 168 143.6 C169.7 148.2, 170.5 154.8, 169.5 159.4 C168.4 164, 165.1 168.6, 161.6 171.2 C158.1 173.7, 152.7 175.4, 148.4 174.7 C144.1 174, 138.9 170.5, 135.8 167 C132.7 163.6, 129.8 158.6, 129.7 153.9 C129.6 149.2, 132 142.7, 135.2 138.7 C138.4 134.7, 146.3 131.1, 149 129.9 C151.7 128.7, 151.3 130.8, 151.5 131.3 M153.1 130.4 C157.2 130.7, 161.4 133.2, 164.3 136.8 C167.2 140.4, 170 147.1, 170.4 151.9 C170.8 156.6, 169.5 161.4, 166.7 165.2 C163.9 169, 157.9 173.5, 153.6 174.7 C149.3 175.9, 144.5 174.6, 141 172.3 C137.5 169.9, 134.1 165.2, 132.7 160.7 C131.2 156.2, 130.9 149.8, 132.3 145.3 C133.8 140.9, 137.6 136.7, 141.3 134 C145 131.3, 152.6 129.7, 154.7 129.1 C156.8 128.5, 154.4 129.9, 154.1 130.4"/><text class="sk-t sk-b" x="150" y="159.14" font-size="21" text-anchor="middle">½</text><circle class="sk-fbad" cx="450" cy="152" r="21"/><path class="sk-lbad" d="M439.9 132.8 C443.5 130.6, 450.6 129.9, 454.8 130.9 C459 132, 462.9 135.6, 465.4 139 C467.9 142.4, 469.8 146.8, 469.8 151.4 C469.7 156, 467.7 162.9, 465 166.6 C462.4 170.4, 458.1 173, 453.8 173.8 C449.5 174.6, 443.2 174.2, 439.3 171.6 C435.4 169, 431.9 162.8, 430.5 158.1 C429 153.3, 428.7 147.7, 430.8 143.2 C433 138.7, 440.5 133, 443.4 130.9 C446.3 128.8, 447.8 130.5, 448.1 130.7 M448.7 130.6 C452.9 130, 460.7 131.4, 464.1 134.4 C467.4 137.4, 468.5 143.5, 468.8 148.4 C469.1 153.4, 467.9 159.9, 465.8 164 C463.6 168, 459.4 171.4, 455.8 172.9 C452.2 174.3, 447.9 174.4, 444.3 172.8 C440.7 171.2, 436.5 167.4, 434.1 163.3 C431.7 159.2, 429.2 152.5, 429.7 148 C430.1 143.5, 433.6 139.5, 436.8 136.2 C440 133, 447.1 129.6, 449.1 128.5 C451.1 127.4, 448.6 128.7, 448.9 129.5"/><text class="sk-t sk-b" x="450" y="159.14" font-size="21" text-anchor="middle">0</text><circle class="sk-f1" cx="206" cy="152" r="21"/><path class="sk-l1" d="M212.4 133.3 C216.4 134.1, 220 137.6, 222.2 141.1 C224.5 144.6, 226.4 150, 225.8 154.2 C225.2 158.4, 221.9 163.3, 218.6 166.2 C215.3 169, 210.1 171.3, 206 171.4 C202 171.5, 197.5 169.4, 194.4 166.7 C191.3 164, 188.7 159.3, 187.5 155.2 C186.4 151, 185.6 145.3, 187.4 141.8 C189.2 138.3, 194.2 135.4, 198.4 134.1 C202.7 132.7, 210.1 133.5, 212.8 133.5 C215.6 133.5, 214.7 134, 214.8 134.2 M203.5 133.7 C207.3 132.9, 212.5 132.4, 216.2 134.5 C219.9 136.5, 224.8 141.8, 226 145.8 C227.2 149.8, 225.1 154.5, 223.6 158.3 C222.1 162.1, 220.5 166.4, 217.1 168.4 C213.8 170.4, 208 171.1, 203.8 170.4 C199.6 169.7, 194.8 167.4, 192 164.2 C189.2 160.9, 186.9 154.9, 186.9 150.9 C186.9 147, 189.3 143.8, 192 140.5 C194.6 137.1, 201 132.3, 202.9 130.8 C204.7 129.3, 203.1 130.9, 202.9 131.5"/><text class="sk-t sk-b" x="206" y="159.14" font-size="21" text-anchor="middle">½</text><circle class="sk-fbad" cx="506" cy="152" r="21"/><path class="sk-lbad" d="M507.6 132.3 C511.7 132.2, 516.2 135.1, 519.2 137.9 C522.3 140.8, 525.2 145.3, 526 149.4 C526.8 153.4, 526 158.5, 523.8 162.3 C521.6 166.1, 517.1 170.7, 513 172.2 C508.8 173.6, 503.1 172.8, 499.1 170.9 C495 169, 490.6 165, 488.7 161 C486.7 157.1, 486.5 151.5, 487.5 147.3 C488.4 143.1, 490.6 138.4, 494.2 135.9 C497.7 133.4, 505.8 132.9, 508.8 132.4 C511.8 131.8, 512.1 132.5, 512.2 132.7 M499.2 131.7 C503 130.1, 508 131.3, 512 133.2 C516.1 135, 521.2 139, 523.4 142.9 C525.5 146.8, 525.7 152.5, 524.9 156.8 C524.2 161.1, 521.8 166.2, 518.9 168.9 C516 171.6, 511.4 173.5, 507.3 173 C503.2 172.5, 498 168.6, 494.3 165.9 C490.6 163.2, 486.3 160.5, 485.3 156.8 C484.3 153, 485.7 147, 488.2 143.4 C490.8 139.7, 498.5 136, 500.7 134.6 C502.8 133.2, 501.2 134.7, 501.1 135"/><text class="sk-t sk-b" x="506" y="159.14" font-size="21" text-anchor="middle">0</text><circle class="sk-f1" cx="262" cy="152" r="21"/><path class="sk-l1" d="M256.6 132.9 C260.4 131.6, 267.2 132.1, 271.2 133.7 C275.2 135.3, 278.9 138.5, 280.6 142.4 C282.3 146.4, 282.6 153, 281.4 157.5 C280.2 161.9, 276.7 166.8, 273.2 169.2 C269.7 171.5, 264.7 171.9, 260.4 171.4 C256 170.9, 250.1 169.3, 247.2 166.2 C244.3 163.2, 242.9 157.4, 242.9 153.2 C242.8 149.1, 243.7 144.8, 246.9 141.3 C250.1 137.8, 259.1 133.3, 262 132 C264.9 130.7, 264.3 133.2, 264.2 133.4 M251 133.6 C254.7 131.2, 262.8 131.3, 267 132.4 C271.2 133.5, 273.8 137, 276.2 140.2 C278.7 143.5, 281.7 147.6, 281.7 151.8 C281.7 156.1, 279.3 162.3, 276.3 165.6 C273.3 168.9, 267.5 170.9, 263.6 171.7 C259.7 172.6, 256.3 172.6, 253 170.6 C249.7 168.5, 245.1 163.8, 243.6 159.3 C242.2 154.8, 243 147.2, 244.3 143.3 C245.6 139.3, 250.1 136.9, 251.4 135.7 C252.7 134.4, 251.6 135.8, 252.1 135.8"/><text class="sk-t sk-b" x="262" y="159.14" font-size="21" text-anchor="middle">½</text><circle class="sk-fbad" cx="562" cy="152" r="21"/><path class="sk-lbad" d="M552.2 135.1 C555.5 132.7, 560 130.4, 564.3 130.9 C568.5 131.5, 574.9 134.8, 577.8 138.3 C580.7 141.9, 581.7 147.7, 581.5 152.1 C581.3 156.5, 579.1 161.3, 576.5 164.7 C573.9 168.1, 569.7 171.6, 565.8 172.5 C561.9 173.4, 556.7 172.6, 553.1 170.3 C549.4 168.1, 545.6 163.2, 543.8 159.1 C542.1 155, 541 149.7, 542.7 145.5 C544.4 141.3, 551.9 135.9, 554.2 133.9 C556.4 132, 556.1 133.6, 556.1 133.8 M571 133.4 C574.7 135.1, 578.1 139.6, 580 143.8 C581.8 148, 583.1 154, 582.1 158.4 C581.1 162.7, 577.2 167.7, 573.9 169.9 C570.5 172.1, 566.6 172.5, 562.1 171.7 C557.6 170.9, 550 168, 546.9 165.1 C543.7 162.2, 543.9 158.5, 543.4 154.4 C543 150.2, 542.1 144.2, 544.2 140.3 C546.2 136.4, 551.3 132, 555.6 131 C560 130.1, 567.7 134, 570.3 134.6 C572.8 135.2, 571.2 134.6, 570.9 134.5"/><text class="sk-t sk-b" x="562" y="159.14" font-size="21" text-anchor="middle">0</text><text class="sk-t" x="150" y="224" font-size="20.5" text-anchor="middle">one try: 50%</text><text class="sk-t" x="450" y="224" font-size="20.5" text-anchor="middle">one try: 50%</text><text class="sk-t sk-c1 sk-b" x="150" y="256" font-size="21" text-anchor="middle">two tries: 75%</text><text class="sk-t sk-c2 sk-b" x="450" y="256" font-size="21" text-anchor="middle">two tries: 50%</text><text class="sk-t sk-c1 sk-b" x="150" y="288" font-size="21" text-anchor="middle">four tries: 94%</text><text class="sk-t sk-c2 sk-b" x="450" y="288" font-size="21" text-anchor="middle">four tries: 50%</text><text class="sk-t" x="300" y="352" font-size="20" text-anchor="middle">The same score on one try, but very</text><text class="sk-t" x="300" y="380" font-size="20" text-anchor="middle">different gains from more tries.</text></svg><figcaption>Both sets have a score of 50% at one try. Only the coin flips gain from a second try.</figcaption></figure>

The formula is right, but we used it wrongly. It is true for **one** task with one chance $$p$$. We put in the average of 50 different tasks. An average of 50% can hide ten coin flips, or five easy tasks and five hopeless ones.

Now the same comparison for Table 5:

<figure class="fig"><svg viewBox="0 0 720 320" role="img" aria-label="GPT-5 goes from 62 to 75 to 82 percent. Equal tasks would give 62, 86 and 98. V3.2-Exp goes from 12 to 18 to 26. Equal tasks would give 12, 23 and 40."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Tasks solved at least once in k tries</text><line class="grid" x1="56" y1="264.0" x2="550" y2="264.0"/><text class="t-tick" x="48.0" y="268.0" text-anchor="end">0%</text><line class="grid" x1="56" y1="209.0" x2="550" y2="209.0"/><text class="t-tick" x="48.0" y="213.0" text-anchor="end">25%</text><line class="grid" x1="56" y1="154.0" x2="550" y2="154.0"/><text class="t-tick" x="48.0" y="158.0" text-anchor="end">50%</text><line class="grid" x1="56" y1="99.0" x2="550" y2="99.0"/><text class="t-tick" x="48.0" y="103.0" text-anchor="end">75%</text><line class="grid" x1="56" y1="44.0" x2="550" y2="44.0"/><text class="t-tick" x="48.0" y="48.0" text-anchor="end">100%</text><text class="t-tick" x="56.0" y="284.0" text-anchor="middle">1</text><text class="t-tick" x="220.7" y="284.0" text-anchor="middle">2</text><text class="t-tick" x="550.0" y="284.0" text-anchor="middle">4</text><polyline class="l1" points="56.0,127.6 220.7,99.0 550.0,83.6"/><g class="mark"><title>GPT-5, paper: 62%</title><circle class="s1 ring" cx="56.0" cy="127.6" r="5"/></g><g class="mark"><title>GPT-5, paper: 75%</title><circle class="s1 ring" cx="220.7" cy="99.0" r="5"/></g><g class="mark"><title>GPT-5, paper: 82%</title><circle class="s1 ring" cx="550.0" cy="83.6" r="5"/></g><text class="t-note" x="562.0" y="87.6" text-anchor="start">GPT-5, paper</text><polyline class="l1" stroke-dasharray='5 5' points="56.0,127.6 220.7,75.8 550.0,48.6"/><g class="mark"><title>if tasks were equal: 62%</title><circle class="s1 ring" cx="56.0" cy="127.6" r="5"/></g><g class="mark"><title>if tasks were equal: 86%</title><circle class="s1 ring" cx="220.7" cy="75.8" r="5"/></g><g class="mark"><title>if tasks were equal: 98%</title><circle class="s1 ring" cx="550.0" cy="48.6" r="5"/></g><text class="t-note" x="562.0" y="52.6" text-anchor="start">if tasks were equal</text><polyline class="l2" points="56.0,237.6 220.7,224.4 550.0,206.8"/><g class="mark"><title>V3.2-Exp, paper: 12%</title><circle class="s2 ring" cx="56.0" cy="237.6" r="5"/></g><g class="mark"><title>V3.2-Exp, paper: 18%</title><circle class="s2 ring" cx="220.7" cy="224.4" r="5"/></g><g class="mark"><title>V3.2-Exp, paper: 26%</title><circle class="s2 ring" cx="550.0" cy="206.8" r="5"/></g><text class="t-note" x="562.0" y="210.8" text-anchor="start">V3.2-Exp, paper</text><polyline class="l2" stroke-dasharray='5 5' points="56.0,237.6 220.7,214.4 550.0,175.9"/><g class="mark"><title>if tasks were equal: 12%</title><circle class="s2 ring" cx="56.0" cy="237.6" r="5"/></g><g class="mark"><title>if tasks were equal: 23%</title><circle class="s2 ring" cx="220.7" cy="214.4" r="5"/></g><g class="mark"><title>if tasks were equal: 40%</title><circle class="s2 ring" cx="550.0" cy="175.9" r="5"/></g><text class="t-note" x="562.0" y="179.9" text-anchor="start">if tasks were equal</text><line class="axis" x1="56" y1="264" x2="550" y2="264"/><text class="t-tick" x="303.0" y="308.0" text-anchor="middle">k, the number of tries</text></svg><figcaption>The dashed lines are the formula with one equal chance for all tasks. Both models gain much less from more tries.</figcaption></figure>

| Model | 2 tries: formula | 2 tries: paper | 4 tries: formula | 4 tries: paper |
|---|---|---|---|---|
| V3.2-Exp | 22.6% | 18% | 40.0% | 26% |
| Sonnet 4.5 | 56.4% | 47% | 81.0% | 62% |
| Gemini 3.0 Pro | 76.0% | 65% | 94.2% | 74% |
| GPT-5-Thinking | 85.6% | 75% | 97.9% | 82% |

All eight values of the paper are lower. So the tasks are probably far from equal: some are solved nearly always, and some nearly never. More tries help with the middle group and do little for the rest. For practice the middle group is good news. Where tries sometimes pass and sometimes fail, a model has something to compare.

<details><summary>For readers who like mathematics: the gap at two tries is a variance</summary>

Each task has its own $$p$$. Write $$\bar p$$ for the average over the tasks:

$$
\text{pass@}2 = 1 - \text{mean}\big((1-p)^2\big) = 1 - (1-\bar p)^2 - \mathrm{Var}(p)
$$

The second step uses one known fact: the mean of a square is the square of the mean plus the **variance**. The variance is the average squared distance from the mean. It measures how different the tasks are.

Check it with the picture. In the right-hand set, each $$p$$ is 0.5 away from the mean, so the variance is 0.25. Then $$1 - 0.25 - 0.25 = 50\%$$. In the left-hand set the variance is 0, and we get 75%.

Now turn it around for GPT-5. The formula gives 85.6%, the table says 75%. So we estimate a variance of about 0.106. This holds only if tries at one task do not influence each other, and the rounded scores of 50 tasks make it rough.

</details>

<details><summary>How many tasks were never solved? A guess from Table 5</summary>

Gemini's 51% of 50 tasks would be 25.5 tasks, and there are no half tasks. So each task was tried more than once. All four pass@4 values **are** whole numbers of tasks: 13, 31, 37 and 41. This fits exactly four tries for each task. That is **our guess**, not a statement of the paper.

Say that a task was solved in $$c$$ of 4 tries. Then pass@2 asks: if I pick 2 of the 4 tries, how often is at least one a success? There are 6 pairs, and $$\binom{4-c}{2}$$ of them hold only failures:

$$
\text{pass@}2 \text{ of this task} = 1 - \frac{\binom{4-c}{2}}{6}
$$

With 2 successes in 4 tries this is $$1 - 1/6 = 83.3\%$$. A computer can now test every mix of 50 tasks. It keeps those within half a point of all three rows:

| Model | Never solved | Solved 1 to 3 times | Solved 4 of 4 |
|---|---|---|---|
| V3.2-Exp | 37 | 10 to 13 | 0 to 3 |
| Sonnet 4.5 | 19 | 22 to 27 | 4 to 9 |
| Gemini 3.0 Pro | 13 | 21 to 29 | 8 to 16 |
| GPT-5-Thinking | 9 | 19 to 27 | 14 to 22 |

If our guess is right, GPT-5 never solved 9 of the 50 tasks. With equal tasks it would be about 1. With another number of tries, these counts change.

[![Terminal: the pass@100 filter, Table 5 against the formula, and the task mixes that fit](/img/papers/deepseek-v32/v32_part9_passk-run.png)](/img/papers/deepseek-v32/v32_part9_passk-run.png)

</details>

> [!WARNING] A common mistake
> Never compute pass@4 from an average pass@1. It gives the best case, in which all tasks are equally hard and the tries are independent. Real sets are mixed, so the true value is lower.

## Does the practice help elsewhere? {§4.3}

> [!PAPER] · §4.3 · page 15
> [![The experiment: RL only on synthetic tasks, without thinking](/img/papers/deepseek-v32/p9-only-synthetic.png)](/img/papers/deepseek-v32/p9-only-synthetic.png)
>
> **What it says:** "We conduct RL only on synthetic agentic tasks in non-thinking mode." They compare with V3.2-SFT, the start, and with V3.2-Exp, "trained with RL only in search and code environments".
>
> **What it means:**
>
> RL, reinforcement learning, is practice with a score. SFT is the model before this practice. From there, it practises only in invented worlds, and then it takes other exams. They turn thinking off, so that longer thinking cannot explain a gain.

The exams are three public tests. [τ²-bench](https://arxiv.org/abs/2506.07982) plays customer service for an airline, a shop and a phone company. MCP-Mark and MCP-Universe give the model tools from real programs: files, a PostgreSQL database, finance data, maps, 3D design.

> [!PAPER] · Figure 5 · page 16
> [![Figure 5: nine charts of scores during RL on synthetic data, with two flat reference lines](/img/papers/deepseek-v32/p9-figure5.png)](/img/papers/deepseek-v32/p9-figure5.png)
>
> **What it says:** "RL training of DeepSeek-V3.2-SFT using exclusively synthetic general agent data."
>
> **What it means:**
>
> Start with one chart, the overall score on τ²-bench. Higher is better: 0.8 means that 80 of 100 tasks are solved.
>
> 1. The green dashes are the start, SFT. They lie near 0.55.
> 2. The blue line is the model during practice. After about 1,900 steps it ends near 0.83.
> 3. The black dashes are V3.2-Exp, for comparison.
>
> Now look at the other eight. In all nine charts the blue line ends above both dashed lines.

We read some values from the charts by eye, so take them as rough:

| Exam | SFT (start) | V3.2-Exp | After practice |
|---|---|---|---|
| τ²-bench, overall | 0.55 | 0.46 | 0.83 |
| τ²-bench, telecom | 0.39 | 0.36 | 0.98 |
| MCP-Mark, files | 0.14 | 0.14 | 0.35 |
| MCP-Mark, PostgreSQL | 0.43 | 0.43 | 0.55 |
| MCP-Universe, finance | 0.47 | 0.46 | 0.63 |
| MCP-Universe, 3D design | 0.13 | 0.15 | 0.38 |

> [!PAPER] · §4.3 · page 16
> [![RL only on code and search does not help on these tests](/img/papers/deepseek-v32/p9-no-transfer.png)](/img/papers/deepseek-v32/p9-no-transfer.png)
>
> **What it says:** "Restricting RL to code and search scenarios does not improve performance on these benchmarks."
>
> **What it means:**
>
> In this experiment, practice on invented tasks raised the scores on other tests. The model with practice on search and code did not score higher there than the start.
>
> Why? Perhaps the invented tasks taught it to combine strange tools and to follow several rules at once. That is a guess. The experiment does not test the reason.

It is a strong result for the smallest pile of Table 1. But read it with four doubts in mind:

1. **The black line is not a perfect control.** V3.2-Exp is another model. It differs in more than its practice tasks.
2. **The first blue point is already high.** On τ²-bench it stands near 0.67, while the start is at 0.55. The paper does not explain this early jump.
3. **The lines are noisy.** On 3D design, the score falls and rises by 0.1 between points. The charts show no error bars.
4. **The authors ran the tests themselves.** For the two MCP tests, they used their own version of the environment (§4.1).

## Try it yourself

Take four tasks with chances 1, 0.5, 0.5 and 0. Work out pass@1 and pass@2 by hand. Then put the average into the formula and compare.

<details><summary>The answer</summary>

Pass@1 is 50%. For two tries, the tasks give 1, 0.75, 0.75 and 0, so pass@2 is 62.5%. The formula with the average gives 75%. The variance is (0.25 + 0 + 0 + 0.25) / 4 = 0.125, which is exactly the gap.

</details>

## Check yourself

<details><summary>A task passes in 1 of 1,000 tries. Will the pass@100 filter keep it?</summary>

Usually not. 1 - 0.999^100 = 9.5%.

</details>

<details><summary>Name two kinds of bad tasks that this filter does not catch.</summary>

Tasks that are too easy, and tasks whose checker accepts a wrong answer.

</details>

<details><summary>Why is the paper's pass@4 lower than the formula with the average?</summary>

The tasks are not equally hard. Some are almost never solved, and more tries do not help there.

</details>

<details><summary>A failed try is good news for a search question and bad news for a general task. Why?</summary>

The search filter looks for questions that are not too easy, and its answer is checked separately. The general filter needs a sign that the task can be solved at all.

</details>

<details><summary>What does Figure 5 compare with the blue line?</summary>

The model before practice (SFT), and V3.2-Exp, which practised only on search and code.

</details>

> [!TAKEAWAYS]
> - A general task stays only if its pass@100 is not zero: at least one try passes.
> - The chance is $$1-(1-p)^k$$: with a 1% chance for each try, a task stays in 63.4% of cases.
> - The filter removes impossible tasks. It does not see easy tasks or a fooled checker.
> - On 50 sampled tasks, V3.2-Exp passes 12% and GPT-5-Thinking 62% at the first try.
> - Four tries help less than the formula says, because the tasks differ: some are solved nearly always, some nearly never.
> - Practice only in invented worlds raised the scores on three outside tests. The model with practice on search and code showed no such gain.

## The page on one map

<figure class="fig sketch mm"><svg viewBox="0 0 600 590" role="group" aria-label="Mind map: Do they work?"><path class="sk-f0" d="M264 255L336 255Q352 255 352 271L352 319Q352 335 336 335L264 335Q248 335 248 319L248 271Q248 255 264 255Z"/><path class="sk-l0" d="M262.4 255.4 C276.8 255.3, 291.1 254, 334.4 253.5 M265.1 255.5 C289.6 255.4, 315.7 255.8, 336.1 255.9 M336 255 C346.4 252.9, 350.1 258.9, 351.9 271.3 M337 253.3 C348.2 256.6, 350.4 260.2, 352.1 270.5 M350.6 269.9 C353.3 282.9, 352.2 290, 353 320.8 M352.4 270.7 C351.8 289.5, 352.7 309.9, 352 318.9 M352 319 C353.1 330.7, 345.6 334.7, 335.9 334 M351.9 320.6 C354.4 329.4, 345.7 336.8, 335.4 335.9 M333.9 334.4 C323.4 335.6, 308.3 333.9, 266.1 336.8 M335.4 335.9 C308.5 334.6, 281.1 335, 264.2 336.1 M264 335 C251.5 335, 249.7 330.3, 247.7 316.9 M263.9 334 C253.1 334.3, 246.2 328.7, 249.2 316.8 M246.3 319.3 C248.5 304.3, 246.9 283.9, 247.8 272.9 M248 319.8 C247.9 306.7, 247.6 292.2, 248.4 271.5 M248 271 C248.5 258.8, 255.3 256.1, 265.3 254.4 M248.7 269.9 C248.1 257.9, 252.4 257, 264.9 254.2 M264 255 C264 255, 264 255, 264 255 M264 255 C264 255, 264 255, 264 255"/><text class="sk-t sk-b" x="300" y="289.1" font-size="19.5" text-anchor="middle">Do they</text><text class="sk-t sk-b" x="300" y="314.1" font-size="19.5" text-anchor="middle">work?</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="205.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 275.0C242 275.0 242 28.5 236 28.5"/><path class="sk-l1" d="M248 276.6C242 276.6 242 30.1 236 30.1"/><path class="sk-f1" d="M11 8L223 8Q233 8 233 18L233 39Q233 49 223 49L11 49Q1 49 1 39L1 18Q1 8 11 8Z"/><path class="sk-l1" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.5 26.3, 234.1 31.2, 232.6 41 M232.3 18.1 C232.2 24.1, 233.4 28.5, 233.4 39.9 M233 39 C231.6 45.3, 228.7 48.9, 221.7 51.2 M234.3 39.6 C231.9 44.3, 227.2 50, 220.7 46.7 M223.1 48.6 C146.5 51.1, 66.8 49.6, 12.9 50.1 M222.1 49.9 C172 48.2, 120 48.6, 11.9 48.8 M11 49 C5.9 50.8, 3 45.2, -0.7 37.6 M12.5 47.3 C4.8 51.1, 0 46.8, 3.3 40.2 M0.6 40.7 C3.1 30.3, 2.7 27, 1.4 19.3 M0.5 37.9 C0.5 30.5, 1 23.7, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">Which tasks stay?</text><g class="mm-n"><path class="sk-l1" d="M7.9 54.9 C7.1 81.4, 9.4 111.6, 6.6 200.3 M6.8 52 C6 106.6, 5.1 162.3, 7.4 197.9"/><text class="sk-t" x="20" y="78" font-size="19.5" text-anchor="start">at least 1 pass in 100</text><text class="sk-t" x="20" y="103" font-size="19.5" text-anchor="start">tries</text><text class="sk-t" x="20" y="137" font-size="19.5" text-anchor="start">1 - (1 - p)^k</text><text class="sk-t" x="20" y="171" font-size="19.5" text-anchor="start">p = 1%: 63.4% stay, p</text><text class="sk-t" x="20" y="196" font-size="19.5" text-anchor="start">= 0: none</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="239.0" width="234" height="171.0" rx="10"/><path class="sk-lbad sk-thick" d="M248 295.0C242 295.0 242 259.5 236 259.5"/><path class="sk-lbad" d="M248 296.6C242 296.6 242 261.1 236 261.1"/><path class="sk-fbad" d="M11 239L223 239Q233 239 233 249L233 270Q233 280 223 280L11 280Q1 280 1 270L1 249Q1 239 11 239Z"/><path class="sk-lbad" d="M10.7 239.7 C54.5 238, 94.8 239.8, 223.8 238.5 M11.2 239.4 C94.1 238.6, 178 239.5, 223.8 239.8 M223 239 C229.8 241, 233.3 244.4, 234.3 248.7 M222 239.1 C229.9 236.9, 235.1 244.1, 234.6 249.7 M233.6 247.7 C233.8 256, 231.4 265.4, 233.8 272 M232 249.5 C233.5 257.1, 232.9 265.6, 232.9 268.9 M233 270 C231.3 277.5, 227.8 279.8, 221.9 281.6 M234 270.8 C231.6 278.6, 231.5 279.2, 225.1 281.3 M224.3 281.1 C177.5 281.1, 132.9 281.9, 12.9 278.1 M223 280.9 C157.7 279.2, 91.6 279.9, 10.2 280.1 M11 280 C2.6 278, 3 277.3, 1.4 272 M10.4 278.4 C5.7 280.5, 1.8 277.4, 1.1 271.5 M2.9 269.7 C-0.9 263.7, 1.1 260.5, 2.2 246.9 M1.9 270.2 C1.5 261.8, 1.8 253.7, 0.5 249.1 M1 249 C2.5 240.7, 2.5 238.8, 11.4 240.8 M2.7 249.2 C2.2 244.3, 6.8 240.1, 9.4 241.2 M11 239 C11 239, 11 239, 11 239 M11 239 C11 239, 11 239, 11 239"/><text class="sk-t sk-b" x="117" y="266.1" font-size="19.5" text-anchor="middle">What slips through?</text><g class="mm-n"><path class="sk-lbad" d="M5.4 283.6 C6.7 308.2, 8.5 329.6, 4.9 398.1 M7.6 283.6 C7.4 307, 7.9 331.2, 6.1 396.6"/><text class="sk-t" x="20" y="309" font-size="19.5" text-anchor="start">tasks that are too</text><text class="sk-t" x="20" y="334" font-size="19.5" text-anchor="start">easy</text><text class="sk-t" x="20" y="368" font-size="19.5" text-anchor="start">a checker that can be</text><text class="sk-t" x="20" y="393" font-size="19.5" text-anchor="start">fooled</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="436.0" width="234" height="146.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 315.0C242 315.0 242 456.5 236 456.5"/><path class="sk-l2" d="M248 316.6C242 316.6 242 458.1 236 458.1"/><path class="sk-f2" d="M11 436L223 436Q233 436 233 446L233 467Q233 477 223 477L11 477Q1 477 1 467L1 446Q1 436 11 436Z"/><path class="sk-l2" d="M12.4 434.6 C53.9 436.2, 97.6 436.4, 222.3 436.3 M11.8 436.9 C61.6 435.1, 111.5 434.8, 222.6 436.3 M223 436 C230.8 437, 233.8 439.4, 235 448 M224.7 435.7 C227.7 437.3, 231.6 438.1, 235.5 445.1 M234.2 445.8 C233.4 451.8, 232.5 457.1, 234.9 468.9 M234 446.8 C233.2 452, 233 458.1, 232.3 466.2 M233 467 C230.9 475.7, 231.3 476.8, 222.2 477.9 M233.7 468 C231.3 473.8, 230.8 479.4, 224.4 477 M221.6 475.8 C166.1 480.9, 114.2 480.2, 12.9 476 M223.8 477.8 C141.5 478, 61.4 477.2, 10.4 477.3 M11 477 C3.7 475.5, 2.9 475.4, -1 467.9 M12.7 475.6 C6.6 475.9, -1.3 474, -1.2 468.8 M0.9 469 C0 458.8, 0 451.6, 3 444.9 M1.2 466.2 C0.3 463.3, 0.5 458, 1.8 445.7 M1 446 C-1 438.8, 4.6 437.2, 10.5 437.2 M-0.9 444.8 C1.9 439, 3.4 437.3, 11.3 433.7 M11 436 C11 436, 11 436, 11 436 M11 436 C11 436, 11 436, 11 436"/><text class="sk-t sk-b" x="117" y="463.1" font-size="19.5" text-anchor="middle">Hard enough?</text><g class="mm-n"><path class="sk-l2" d="M7.3 482.7 C3.9 498.4, 5.1 517.2, 7.5 566.6 M6.1 481.2 C7.6 504.1, 7.3 525.5, 7 568"/><text class="sk-t" x="20" y="506" font-size="19.5" text-anchor="start">50 tasks, first try</text><text class="sk-t" x="20" y="540" font-size="19.5" text-anchor="start">V3.2-Exp 12%, GPT-5</text><text class="sk-t" x="20" y="565" font-size="19.5" text-anchor="start">62%</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="19.5" width="234" height="255.0" rx="10"/><path class="sk-l4 sk-thick" d="M352 285.0C358 285.0 358 52.5 364 52.5"/><path class="sk-l4" d="M352 286.6C358 286.6 358 54.1 364 54.1"/><path class="sk-f4" d="M377 19.5L589 19.5Q599 19.5 599 29.5L599 75.5Q599 85.5 589 85.5L377 85.5Q367 85.5 367 75.5L367 29.5Q367 19.5 377 19.5Z"/><path class="sk-l4" d="M376.2 20 C419.3 17.1, 462.5 19.4, 590.6 20.6 M376.6 19 C435.6 21, 493.8 19.7, 589.4 19.3 M589 19.5 C597.8 19.5, 600.4 20.9, 597.4 29.5 M589 18.7 C596.6 19.2, 599.2 23.6, 597.3 27.1 M600.8 30.5 C599.5 41.1, 600 53.8, 597.7 77.4 M599.8 28.5 C598.5 47.1, 598.7 64.7, 600 74.9 M599 75.5 C600.9 80.9, 596.4 85.3, 588.4 85.8 M599.5 76.7 C596.9 80.4, 596.1 86, 589.7 84.1 M588.7 85.8 C524.6 83.5, 457.6 85.1, 378.9 85.3 M588.7 86.3 C535.6 86.5, 483.8 86, 376.7 86 M377 85.5 C370.8 84.5, 368.8 80.6, 367 75.4 M376.6 84.2 C368.4 87.9, 366.5 82, 367.7 77.7 M364.9 75.5 C366.1 62.1, 368.5 47.5, 365.3 29.4 M366.4 76 C366.6 64.1, 366.6 53.9, 366.9 28.7 M367 29.5 C365.8 23.5, 368.2 17.7, 375.6 20.1 M366 31.2 C367.7 25.2, 371.1 21.1, 379.2 17.7 M377 19.5 C377 19.5, 377 19.5, 377 19.5 M377 19.5 C377 19.5, 377 19.5, 377 19.5"/><text class="sk-t sk-b" x="483" y="46.6" font-size="19.5" text-anchor="middle">Why do 4 tries help</text><text class="sk-t sk-b" x="483" y="71.6" font-size="19.5" text-anchor="middle">so little?</text><g class="mm-n"><path class="sk-l4" d="M370.8 88.9 C373.3 121.8, 369.6 159.9, 371.8 259.9 M372.9 90.3 C371.6 141, 372.8 192.2, 374 260"/><text class="sk-t" x="386" y="114.5" font-size="19.5" text-anchor="start">formula 97.9%,</text><text class="sk-t" x="386" y="139.5" font-size="19.5" text-anchor="start">measured 82%</text><text class="sk-t" x="386" y="173.5" font-size="19.5" text-anchor="start">the formula needs</text><text class="sk-t" x="386" y="198.5" font-size="19.5" text-anchor="start">equal tasks</text><text class="sk-t" x="386" y="232.5" font-size="19.5" text-anchor="start">easy and hopeless ones</text><text class="sk-t" x="386" y="257.5" font-size="19.5" text-anchor="start">gain nothing</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="340.5" width="234" height="230.0" rx="10"/><path class="sk-l3 sk-thick" d="M352 305.0C358 305.0 358 361.0 364 361.0"/><path class="sk-l3" d="M352 306.6C358 306.6 358 362.6 364 362.6"/><path class="sk-f3" d="M377 340.5L589 340.5Q599 340.5 599 350.5L599 371.5Q599 381.5 589 381.5L377 381.5Q367 381.5 367 371.5L367 350.5Q367 340.5 377 340.5Z"/><path class="sk-l3" d="M377.8 339 C418.6 344.3, 461.4 341, 589.1 342.3 M377.3 340.5 C445.5 339.5, 512.1 339, 588.3 339.8 M589 340.5 C594.4 339.5, 600.9 344.4, 598.2 348.5 M587.3 339.2 C594.4 338.6, 600.8 341.6, 598.2 351.6 M597 352.7 C599.9 358, 597.4 363.6, 598.8 373.3 M599.6 349.8 C599.6 356.3, 600.2 362, 599.5 371.2 M599 371.5 C600.5 378.1, 595.5 381.2, 588.7 381.2 M599.2 372.9 C596.6 379.7, 595.4 380.1, 589.1 383.7 M589.8 383.3 C513.2 378.4, 438.9 378.5, 378.9 382.2 M589.6 382.3 C521.4 382.4, 453.6 382.3, 376.9 382.2 M377 381.5 C371.8 381, 368.8 377.7, 369.1 370.4 M379 380.4 C369.2 382.3, 368.4 377.6, 365.4 374 M367.3 369.5 C367.3 368.1, 367.7 361.1, 366.1 351.4 M367.8 371 C367.9 366.2, 367.6 360.3, 366.1 351.4 M367 350.5 C366.6 345.6, 370.2 340.2, 379.1 340.5 M366.8 350.8 C367.4 343.8, 372.8 342.3, 376 339.2 M377 340.5 C377 340.5, 377 340.5, 377 340.5 M377 340.5 C377 340.5, 377 340.5, 377 340.5"/><text class="sk-t sk-b" x="483" y="367.6" font-size="19.5" text-anchor="middle">Does it carry over?</text><g class="mm-n"><path class="sk-l3" d="M372.7 387.1 C373.3 420.4, 373.5 452.1, 374.4 556.8 M373.7 384.7 C371.6 443.9, 371.9 503.3, 372.7 555.4"/><text class="sk-t" x="386" y="410.5" font-size="19.5" text-anchor="start">τ²-bench: about 0.55</text><text class="sk-t" x="386" y="435.5" font-size="19.5" text-anchor="start">→ 0.83</text><text class="sk-t" x="386" y="469.5" font-size="19.5" text-anchor="start">V3.2-Exp, search and</text><text class="sk-t" x="386" y="494.5" font-size="19.5" text-anchor="start">code practice: no gain</text><text class="sk-t" x="386" y="528.5" font-size="19.5" text-anchor="start">but: no error bars,</text><text class="sk-t" x="386" y="553.5" font-size="19.5" text-anchor="start">and an early jump</text></g></g></svg><figcaption>The tasks are hard but possible, and practice on them also raised the scores on three other tests.</figcaption></figure>

The training is complete: a fast reader, stable practice, and many worlds to practise in. [Part 10](part-10-results.md) opens the exam results.

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [SWE-bench](https://arxiv.org/abs/2310.06770) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)
