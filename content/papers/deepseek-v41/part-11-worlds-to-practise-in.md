---
title: "Worlds to Practise In"
description: "V4.1 learned with the methods of V4, but with far more places to practise. We follow one task through the factory, and let 16 planners with old news fill 200 machines."
part: 11
covers: "§5.1 introduction, §5.1.1, §5.1.2, §5.1.3, Figures 7 and 8"
date: 2027-01-02
tags: [deepseek, reinforcement-learning, agents, post-training, llm]
---

You can read ten books about swimming. At some point, you need a pool.

In its first training, a model has read a lot of code. It can write programs. But reading is not the same as working on one: try, run, look, try again. For that it needs a pool: a real folder with real files, a tool that runs them, and somebody who says whether it worked.

This page is about building such pools, by the million. And about swimmers who pull the plug.

## Nothing new, and much more {§5.1}

> [!PAPER] · §5.1 · page 25
> [![No new algorithms, better tasks](/img/papers/deepseek-v41/p11-data.png)](/img/papers/deepseek-v41/p11-data.png)
>
> **What it says:** the authors "refrain from introducing novel post-training algorithms". Their work is in what the model is trained on "rather than how it is optimized". Better tasks and environments "account for essentially all of the observed gains".
>
> **What it means:**
>
> **Post-training** is everything after the model has learned language. The steps are those of V4. First the model copies good examples. Then it learns by trial and reward, which is called **reinforcement learning**, RL. Last, one model learns from many specialists. [The V4 series](/papers/deepseek-v4/part-10-specialists-and-habits) explains these steps.
>
> The claim is strong: with an ordinary method, the gains came from better practice. The paper gives no test that separates the two.

## What is a task? {§5.1.1}

> [!PAPER] · §5.1.1 · page 25
> [![A task is a triplet](/img/papers/deepseek-v41/p11-triplet.png)](/img/papers/deepseek-v41/p11-triplet.png)
>
> **What it says:** each task is "a triplet (problem, environment, verification system)". It is judged by difficulty and correctness, and these two serve "as reward signals" for a model that builds tasks.
>
> **What it means:**
>
> - The **problem**: "The average in this program is wrong. Repair it."
> - The **environment**: a small computer with the files.
> - The **verification**: a program that checks the result.
>
> Many of these tasks are written by an **agent**, a model that uses tools. So there are two jobs with two rewards. The builder is paid for a task that is hard enough and has no serious mistakes. Hard alone is easy to reach: an impossible task is very hard. The solver is paid if the check says yes.

<figure class="fig sketch"><svg viewBox="0 0 600 300" role="img" aria-label="A practice task has three parts: a problem, a world to work in, and a judge. If one is broken, the lesson is wrong."><path class="sk-f2" d="M32 50L178 50Q190 50 190 62L190 128Q190 140 178 140L32 140Q20 140 20 128L20 62Q20 50 32 50Z"/><path class="sk-l2" d="M29.8 48.6 C63.1 51.3, 90.5 51, 176.3 48.6 M31.4 49.8 C82 51.6, 134.7 51.6, 177.9 49.2 M178 50 C185.1 48.6, 189.7 53.7, 190.5 63.7 M178.7 50.6 C188.4 49.5, 190.5 53.7, 190.7 64.2 M190 63.9 C190.8 84.2, 191.4 102.9, 189.6 130 M189.3 62.1 C188.7 80.2, 190 96.7, 190.4 128.9 M190 128 C188.6 135.7, 185.1 139.9, 176.7 142.2 M191.3 128.6 C188.9 134.7, 183.5 141, 175.7 137.7 M178.2 139.5 C125.7 141.9, 69.8 140.2, 34.2 141.3 M177 141 C143.1 139.4, 106.9 139.8, 33 139.8 M32 140 C25.6 141.8, 22 135.5, 18.3 126.6 M33.5 138.3 C24.5 142.1, 19 137.1, 22.3 129.2 M19.6 129.7 C22.1 104.3, 21.7 86.1, 20.4 63.3 M19.5 126.9 C19.1 102.8, 19.6 79.4, 20.3 62.6 M20 62 C20.7 55.7, 24.5 48.4, 33.3 48 M20.8 63.6 C21.5 53.3, 24.8 50.8, 33.6 51.7 M32 50 C32 50, 32 50, 32 50 M32 50 C32 50, 32 50, 32 50"/><text class="sk-t sk-b" x="105" y="89" font-size="20" text-anchor="middle">problem</text><text class="sk-t" x="105" y="114.6" font-size="20" text-anchor="middle">what to do</text><path class="sk-f1" d="M227 50L373 50Q385 50 385 62L385 128Q385 140 373 140L227 140Q215 140 215 128L215 62Q215 50 227 50Z"/><path class="sk-l1" d="M227.9 51.9 C255.6 48, 287.1 49, 372.6 51.3 M226.8 49 C281.7 48.6, 334.9 50.2, 373.4 48.9 M373 50 C382.8 48.1, 385 52.7, 385.9 60.5 M372.8 50.4 C379.8 51.2, 383.8 54.7, 386.1 63.4 M385.3 60.1 C383.8 78.3, 385.1 94, 383 130 M385.3 62.3 C385.2 77, 384.5 90.2, 384 127.9 M385 128 C385.7 134, 379.6 142.1, 371.8 139.7 M386.1 126.5 C386.3 136.3, 380.7 140.1, 372.9 142 M371.6 140.4 C316.5 139.3, 258.7 141.1, 229.2 141.7 M373.6 141 C333.2 140.4, 291.3 139.9, 227 139.9 M227 140 C221.1 139.9, 217 133.9, 216.5 126.1 M225.3 138.4 C219.9 141.3, 214.9 136.9, 213.6 126.8 M213.6 126.5 C214.8 109.5, 215.6 88.6, 215.8 63.8 M215.2 127.5 C214.8 109.1, 214.1 91.2, 214.9 61.2 M215 62 C216.1 51.8, 220.6 49.1, 225.6 49.9 M216.2 62.9 C216.4 52.1, 218.1 48.4, 227 49.5 M227 50 C227 50, 227 50, 227 50 M227 50 C227 50, 227 50, 227 50"/><text class="sk-t sk-b" x="300" y="89" font-size="20" text-anchor="middle">world</text><text class="sk-t" x="300" y="114.6" font-size="20" text-anchor="middle">files and tools</text><path class="sk-f3" d="M422 50L568 50Q580 50 580 62L580 128Q580 140 568 140L422 140Q410 140 410 128L410 62Q410 50 422 50Z"/><path class="sk-l3" d="M421.7 50.7 C452.4 48.7, 479.3 50.8, 568.9 49.5 M422.2 50.4 C479.2 49.5, 537.4 50.4, 568.9 50.9 M568 50 C576.1 52, 580.3 56.1, 581.3 61.7 M567 50.1 C576.2 47.9, 582.1 55.7, 581.6 62.7 M580.6 60.7 C581.2 85.5, 578.9 111.5, 580.8 130 M579 62.5 C579.9 87, 579.4 112.3, 579.9 126.9 M580 128 C578.3 136.8, 574.2 139.8, 566.9 141.6 M581 128.8 C578.6 137.9, 577.9 139.2, 570.1 141.3 M569.5 141.3 C536.4 140.5, 505.9 141.5, 424.2 137.8 M568 141 C523.4 139.1, 477.8 140, 421.1 140.1 M422 140 C412.3 138, 412 136.6, 410.4 130 M421.4 138.4 C415.4 140.5, 410.8 136.7, 410.1 129.5 M411.9 127.7 C407.5 110.2, 409.5 95.5, 411.2 59.9 M410.9 128.2 C410.5 102.2, 410.8 76.6, 409.5 62.1 M410 62 C411.5 52.4, 412.2 49.8, 422.4 51.8 M411.7 62.2 C411.2 56, 416.5 51.1, 420.4 52.2 M422 50 C422 50, 422 50, 422 50 M422 50 C422 50, 422 50, 422 50"/><text class="sk-t sk-b" x="495" y="89" font-size="20" text-anchor="middle">judge</text><text class="sk-t" x="495" y="114.6" font-size="20" text-anchor="middle">did it work?</text><path class="sk-l0" d="M103.4 145.6 C135.2 159.8, 167.9 168.8, 257.9 198.1 M105.6 145.6 C137.9 157.1, 171.5 168.1, 259.1 196.6"/><path class="sk-l0" d="M260.6 195.5 C257.7 196.9, 255.7 197.6, 247.1 199.1 M260.3 196.4 C257.3 197.1, 254.4 197.7, 247.2 199.1"/><path class="sk-l0" d="M260.1 196.6 C257.6 194, 256.4 192.5, 251.6 185.7 M259.7 196.1 C257.9 193.8, 255.6 191, 251.5 186.2"/><path class="sk-l0" d="M299.1 146.6 C299.3 155, 300.3 167.7, 301.9 197.2 M299.5 145.4 C299 160.5, 298.4 172.8, 300.5 195.8"/><path class="sk-l0" d="M299.2 195.8 C299.3 193.1, 296.6 192.2, 292.9 184.7 M300 196.3 C297.7 192.8, 296.1 189.5, 293.6 184.7"/><path class="sk-l0" d="M300.3 195.4 C301.1 194.4, 302.6 190.8, 306.7 185.6 M300.1 196 C302.3 192.5, 304 188.7, 306.4 184.6"/><path class="sk-l0" d="M494.7 147.6 C464.8 157.2, 433.9 164.7, 341.4 196.3 M495.7 145.2 C441.7 162.9, 389.1 181, 339.7 194.9"/><path class="sk-l0" d="M339.4 196.2 C341.2 194, 342.8 191.6, 348 185.7 M340.4 196.2 C342.9 192.4, 346 189, 348.6 186.5"/><path class="sk-l0" d="M340.6 195.7 C342.6 196.1, 345 196.7, 352.5 199.4 M339.7 195.9 C345.2 196.9, 350 198, 352.9 199.2"/><path class="sk-f4" d="M222 202L378 202Q390 202 390 214L390 240Q390 252 378 252L222 252Q210 252 210 240L210 214Q210 202 222 202Z"/><path class="sk-l4" d="M222.3 200.1 C255.3 200.2, 285.9 201.3, 379 201.4 M221.6 200.9 C254.5 201, 285.8 202.3, 379.1 202.3 M378 202 C386.7 203.3, 388.6 207, 390.7 212.3 M377.3 199.8 C385.3 202, 390 208, 391 212 M389.2 214.1 C391.4 220.3, 391.8 227.8, 392.1 241.8 M390.2 214 C388.9 221.2, 390.2 230.1, 389.4 240.2 M390 240 C390.7 245.8, 384.1 251.7, 378.2 250.4 M389.6 241.7 C392.1 245.9, 384.3 251.9, 376.7 251.5 M377.2 253.2 C339.6 250.7, 298.9 251.7, 224.1 250.4 M378.4 252.8 C338.7 254.4, 297.6 253, 222.5 251.1 M222 252 C213.3 252.6, 211.7 249.8, 211.7 241.2 M224.2 251.1 C214.6 249.7, 210.1 246.7, 209 238.1 M210.7 238.3 C211.6 231.4, 212.4 227.9, 210.6 212.5 M209.3 239.9 C210.1 231.7, 209.6 226, 209.6 214 M210 214 C211.3 205.6, 213.6 200.1, 222.4 200.9 M211.6 215.9 C209.8 206.3, 214.7 204.3, 219.7 201.7 M222 202 C222 202, 222 202, 222 202 M222 202 C222 202, 222 202, 222 202"/><text class="sk-t sk-b" x="300" y="233.8" font-size="20" text-anchor="middle">one lesson</text><text class="sk-t" x="300" y="284" font-size="21" text-anchor="middle">hard enough, and no mistakes inside</text></svg><figcaption>If one of the three is broken, the model learns the wrong thing.</figcaption></figure>

There are two kinds of worlds. For office work, the authors build imitations of common tools, with the same inputs and outputs. They also collect cases in which the model failed for real users, and build them again as practice. For programming, they start from real projects.

## The factory {§5.1.1}

> [!PAPER] · §5.1.1 · page 26
> [![How a coding task is built and checked](/img/papers/deepseek-v41/p11-coding.png)](/img/papers/deepseek-v41/p11-coding.png)
>
> **What it says:** several agents work together. One decides whether a project "can be automatically verified". The check has "fail-to-pass and pass-to-pass points". Another removes traces "that could leak the task solution". After a test by several solvers, a "quality-inspection agent" looks at everything. If something is wrong, it is repaired and "the task re-enters verification".
>
> **What it means:**
>
> A **fail-to-pass** point fails before the repair and must succeed after it. So it proves that something was done. A **pass-to-pass** point works before and must still work after. So it guards this one thing against damage.

<figure class="fig"><svg viewBox="0 0 720 236" role="img" aria-label="Four steps: can it run, build it, try it, inspect. If the inspection fails, a repair step fixes the task and it is checked again."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">From a code project to a practice task</text><rect class="box-2" x="20.0" y="50.0" width="146.0" height="70.0" rx="10"/><text class="t-strong" x="93.0" y="80.0" text-anchor="middle">Can it run?</text><text class="t-tick" x="93.0" y="102.0" text-anchor="middle">choose a project</text><line class="edge" x1="168.0" y1="85.0" x2="190.0" y2="85.0" marker-end="url(#ah)"/><rect class="box-2" x="194.0" y="50.0" width="146.0" height="70.0" rx="10"/><text class="t-strong" x="267.0" y="80.0" text-anchor="middle">Build it</text><text class="t-tick" x="267.0" y="102.0" text-anchor="middle">remove the traces</text><line class="edge" x1="342.0" y1="85.0" x2="364.0" y2="85.0" marker-end="url(#ah)"/><rect class="box-1" x="368.0" y="50.0" width="146.0" height="70.0" rx="10"/><text class="t-strong" x="441.0" y="80.0" text-anchor="middle">Try it</text><text class="t-tick" x="441.0" y="102.0" text-anchor="middle">several solvers</text><line class="edge" x1="516.0" y1="85.0" x2="538.0" y2="85.0" marker-end="url(#ah)"/><rect class="box-1" x="542.0" y="50.0" width="146.0" height="70.0" rx="10"/><text class="t-strong" x="615.0" y="80.0" text-anchor="middle">Inspect</text><text class="t-tick" x="615.0" y="102.0" text-anchor="middle">find mistakes</text><rect class="box" x="194.0" y="168.0" width="320.0" height="56.0" rx="10"/><text class="t-strong" x="354.0" y="192.0" text-anchor="middle">Repair</text><text class="t-tick" x="354.0" y="212.0" text-anchor="middle">fix errors, make it harder or easier</text><path class="edge" d="M615 122 V196 H518" marker-end="url(#ah)"/><path class="edge" d="M267 166 V124" marker-end="url(#ah)"/><text class="t-note" x="625.0" y="164.0" text-anchor="start">not good</text><text class="t-note" x="120.0" y="156.0" text-anchor="start">and check again</text></svg><figcaption>The steps of the factory. Each arrow back means: not good enough yet.</figcaption></figure>

Here is a tiny task. A program should calculate a mean, but it divides by one less than the number of values. For 2, 4 and 6, it gives $$12 / 2 = 6$$ in place of $$12 / 3 = 4$$. We ran three tests before and after the repair:

| Test | Before | After | Kind |
|---|---|---|---|
| the mean of 2, 4, 6 is 4 | fails (6) | passes | fail-to-pass |
| the mean of 5, 5 is 5 | fails (10) | passes | fail-to-pass |
| the mean of 0, 0, 0 is 0 | passes | passes | pass-to-pass |

The third test does not see the error, because 0 divided by 2 and 0 divided by 3 are both 0. If the judge had only this test, the model would get full reward for doing nothing. That is a broken task, and such tasks are the reason for the inspection.

## More practice, better results {§5.1.2}

> [!PAPER] · Figure 7 · page 27
> [![Figure 7: four tests over the training steps](/img/papers/deepseek-v41/p11-figure7.png)](/img/papers/deepseek-v41/p11-figure7.png)
>
> **What it says:** performance "improves on various code agent benchmarks as RL training scales". A longer context of 1M tokens "continues to improve performance" on very long tasks.
>
> **What it means:**
>
> Each box is one test. The solid line is the share of tasks solved with one try (Pass@1), with its scale on the left. The dashed line is how many thousand tokens the model writes, with its scale on the right. The labels 512K and 1M are something else: how much text the model can have in view at once. The steps of training go from left to right.
>
> All four solid lines end higher than they start. But look closely: the dashed lines go up too. So a part of the gain may come from longer work. After a merge, some lines also start again with fewer tokens and better results.

The lines also have steps back. In Terminal-Bench 2.1, the solid line jumps up and down by several points. Single measurements are noisy, and the direction is what counts.

Why are the lines broken into pieces?

> [!PAPER] · §5.1.2 · page 27
> [![Merging models between training runs](/img/papers/deepseek-v41/p11-merge.png)](/img/papers/deepseek-v41/p11-merge.png)
>
> **What it says:** the authors use "model merging to reinitialize successive RL runs", "combining improvements acquired along different optimization paths".
>
> **What it means:**
>
> Several copies of the model practise in different places. Then they are merged into one, and a new round starts from it. The simplest way to merge is the average of each weight. The paper does not say which way the authors use. Each piece of a line is one round.

> [!PAPER] · Figure 8 · page 28
> [![Figure 8: training with several frameworks at once](/img/papers/deepseek-v41/p11-figure8.png)](/img/papers/deepseek-v41/p11-figure8.png)
>
> **What it says:** performance "improves with cumulative RL steps" when the model trains with several versions of one framework (left), and "across heterogeneous scaffolds" (right).
>
> **What it means:**
>
> A **scaffold** is the program around the model: it shows the files, runs the commands and returns the results. Each has its own commands and habits. A model that practised with only one may be lost in another. The light lines are the single scaffolds or versions, and the strong lines are their averages: solid for solved tasks, dashed for the length.
>
> Look at the last break in the left picture. The score stays nearly the same, and the length falls by almost a half. So more practice does not always mean longer work.

## The diary outside the engine {§5.1.2}

One practice session can last for hours. But the GPUs of the trainer may be taken away at any moment, when something more urgent needs them.

> [!PAPER] · §5.1.2 · page 27
> [![Rollouts live outside the trainer](/img/papers/deepseek-v41/p11-split.png)](/img/papers/deepseek-v41/p11-split.png)
>
> **What it says:** a separate container "orchestrates the rollout" and brings all scaffolds into one common form. This means "separating long-lived rollouts from fine-grained training scheduling". A session can be suspended and continued later.
>
> **What it means:**
>
> A **rollout** is one try of the model at a task. The **sandbox** has the files and runs the tools. The **worker** leads the session and keeps its diary. The **trainer** changes the weights. If the trainer must stop, the session is put to sleep with its files, and goes on later.

<figure class="fig sketch"><svg viewBox="0 0 600 320" role="img" aria-label="Three separate places. The sandbox runs the tools. The worker writes the diary. The trainer holds the model and may be stopped at any time."><path class="sk-f2" d="M32 60L168 60Q180 60 180 72L180 148Q180 160 168 160L32 160Q20 160 20 148L20 72Q20 60 32 60Z"/><path class="sk-l2" d="M29.8 58.6 C61.1 61.2, 86.5 60.9, 166.3 58.6 M31.4 59.8 C78.5 61.4, 127.7 61.4, 167.9 59.2 M168 60 C175.1 58.6, 179.7 63.7, 180.5 73.7 M168.7 60.6 C178.4 59.5, 180.5 63.7, 180.7 74.2 M180 73.9 C180.8 97.3, 181.4 119.1, 179.6 150 M179.3 72.1 C178.6 92.9, 179.9 112.1, 180.4 148.9 M180 148 C178.6 155.7, 175.1 159.9, 166.7 162.2 M181.3 148.6 C178.9 154.7, 173.5 161, 165.7 157.7 M168.2 159.5 C119.4 161.8, 67.1 160.1, 34.2 161.3 M167 161 C135.5 159.4, 101.7 159.8, 33 159.8 M32 160 C25.6 161.8, 22 155.5, 18.3 146.6 M33.5 158.3 C24.5 162.1, 19 157.1, 22.3 149.2 M19.6 149.7 C22.1 121, 21.7 99.4, 20.4 73.3 M19.5 146.9 C19 119.1, 19.5 92, 20.3 72.6 M20 72 C20.7 65.7, 24.5 58.4, 33.3 58 M20.8 73.6 C21.5 63.3, 24.8 60.8, 33.6 61.7 M32 60 C32 60, 32 60, 32 60 M32 60 C32 60, 32 60, 32 60"/><text class="sk-t sk-b" x="100" y="104" font-size="20" text-anchor="middle">sandbox</text><text class="sk-t" x="100" y="129.6" font-size="20" text-anchor="middle">tools, files</text><path class="sk-f1" d="M232 60L368 60Q380 60 380 72L380 148Q380 160 368 160L232 160Q220 160 220 148L220 72Q220 60 232 60Z"/><path class="sk-l1" d="M232.9 61.9 C258.6 58.1, 288.1 59.1, 367.6 61.3 M231.8 59 C283 58.6, 332.5 60.2, 368.4 58.9 M368 60 C377.8 58.1, 380 62.7, 380.9 70.5 M367.8 60.4 C374.8 61.2, 378.8 64.7, 381.1 73.4 M380.3 70.1 C378.9 90.7, 380.2 108.8, 378 150 M380.3 72.3 C380.2 89.2, 379.5 104.6, 379 147.9 M380 148 C380.7 154, 374.6 162.1, 366.8 159.7 M381.1 146.5 C381.3 156.3, 375.7 160.1, 367.9 162 M366.6 160.4 C315.4 159.3, 261.5 161.1, 234.2 161.7 M368.6 161 C331 160.4, 291.8 159.9, 232 159.9 M232 160 C226.1 159.9, 222 153.9, 221.5 146.1 M230.3 158.4 C224.9 161.3, 219.9 156.9, 218.6 146.8 M218.6 146.5 C219.7 126.5, 220.5 102.7, 220.8 73.8 M220.2 147.5 C219.8 126.3, 219.1 105.6, 219.9 71.2 M220 72 C221.1 61.8, 225.6 59.1, 230.6 59.9 M221.2 72.9 C221.4 62.1, 223.1 58.4, 232 59.5 M232 60 C232 60, 232 60, 232 60 M232 60 C232 60, 232 60, 232 60"/><text class="sk-t sk-b" x="300" y="91.2" font-size="20" text-anchor="middle">worker</text><text class="sk-t" x="300" y="116.8" font-size="20" text-anchor="middle">keeps the</text><text class="sk-t" x="300" y="142.4" font-size="20" text-anchor="middle">diary</text><path class="sk-f3" d="M432 60L568 60Q580 60 580 72L580 148Q580 160 568 160L432 160Q420 160 420 148L420 72Q420 60 432 60Z"/><path class="sk-l3" d="M431.7 60.7 C460.4 58.6, 485.3 60.8, 568.9 59.5 M432.2 60.4 C485.3 59.5, 539.5 60.4, 568.9 60.9 M568 60 C576.1 62, 580.3 66.1, 581.3 71.7 M567 60.1 C576.2 57.9, 582.1 65.7, 581.6 72.7 M580.6 70.7 C581.3 99.2, 579 128.8, 580.8 150 M579 72.5 C579.8 100.7, 579.2 129.7, 579.9 146.9 M580 148 C578.3 156.8, 574.2 159.8, 566.9 161.6 M581 148.8 C578.6 157.9, 577.9 159.2, 570.1 161.3 M569.5 161.3 C538.6 160.4, 510.2 161.4, 434.2 157.8 M568 161 C526.5 159.1, 484.1 160, 431.1 160.1 M432 160 C422.3 158, 422 156.6, 420.4 150 M431.4 158.4 C425.4 160.5, 420.8 156.7, 420.1 149.5 M421.9 147.7 C417.4 127.6, 419.4 110.4, 421.2 69.9 M420.9 148.2 C420.5 118.3, 420.8 88.8, 419.5 72.1 M420 72 C421.5 62.4, 422.2 59.8, 432.4 61.8 M421.7 72.2 C421.2 66, 426.5 61.1, 430.4 62.2 M432 60 C432 60, 432 60, 432 60 M432 60 C432 60, 432 60, 432 60"/><text class="sk-t sk-b" x="500" y="104" font-size="20" text-anchor="middle">trainer</text><text class="sk-t" x="500" y="129.6" font-size="20" text-anchor="middle">GPUs</text><path class="sk-l0" d="M182.4 95.6 C189.1 98.2, 197.2 97.2, 213.9 98.1 M184.6 95.6 C190.2 95.3, 197.5 95.7, 215.1 96.6"/><path class="sk-l0" d="M216.6 95.5 C214 97.7, 212.3 99.1, 204.6 102.8 M216.3 96.4 C213.7 98, 211.1 99.5, 204.7 102.8"/><path class="sk-l0" d="M216.1 96.6 C213.1 94.6, 211.3 93.8, 205 88.8 M215.7 96.1 C213.2 94.6, 210.3 92.6, 204.9 89.3"/><path class="sk-l0" d="M215.1 128.6 C209.4 127.3, 204 129.9, 185.9 129.2 M215.5 127.4 C206.8 128.5, 197.3 126.9, 184.5 127.8"/><path class="sk-l0" d="M183.2 127.8 C186.9 126, 187.8 126, 194.7 121.1 M184 128.3 C187 126.2, 190.8 124.2, 195.5 121.1"/><path class="sk-l0" d="M184.3 127.4 C185.9 130, 188.3 130, 195.2 135.4 M184.1 128 C187.8 130.2, 190.9 132.1, 194.9 134.4"/><path class="sk-l0" d="M383.7 97.6 C391.4 96.6, 397.9 94, 417.4 96.3 M384.7 95.2 C395 96.1, 406.3 97, 415.7 94.9"/><path class="sk-l0" d="M415.4 96.2 C413.2 97.2, 410.9 98.1, 404.3 102.2 M416.4 96.2 C411.8 98.3, 407.7 100.9, 404.9 103"/><path class="sk-l0" d="M416.6 95.7 C413.9 94.3, 411.5 92.9, 404.7 89.7 M415.7 95.9 C412 93.3, 407.6 90.7, 405.1 89.5"/><path class="sk-l0" d="M416.3 126.1 C411.7 125.8, 404.7 127, 385 127.4 M415.6 126.9 C409.8 127.5, 402.4 128.8, 385.1 128.3"/><path class="sk-l0" d="M383.7 128.5 C386.1 127.2, 388 125.2, 394.4 122 M384 128.1 C386.4 126.2, 389.3 124.9, 394.9 121.3"/><path class="sk-l0" d="M383.2 128.1 C386.8 129.5, 388.6 130.5, 394.9 134.8 M384.1 127.8 C386.4 129.4, 389.4 131.1, 395.1 134.6"/><text class="sk-t" x="200" y="214" font-size="21" text-anchor="middle">these live for hours</text><text class="sk-t" x="500" y="214" font-size="21" text-anchor="middle">may be stopped</text><path class="sk-l0 sk-dash" d="M400.9 39.1 C400.8 78.8, 403.8 118.4, 400.6 234.5 M400.8 40.9 C400.7 93.9, 400.9 146.1, 400.3 235.5"/><text class="sk-t" x="300" y="280" font-size="21" text-anchor="middle">if the trainer stops, the session is only put to sleep</text></svg><figcaption>The dashed line separates what must live long from what may be stopped.</figcaption></figure>

## Millions of small computers {§5.1.3}

Each try needs its own small computer, a **sandbox**, so that it cannot easily break anything outside. The training of V4.1 needed "millions of concurrent sandbox instances". The system for this is called DSec. [Our page on it](/writings/deepseek-late-2026-kernels-chips-and-sandboxes) has more. Here is one idea from it that is worth a closer look.

> [!PAPER] · §5.1.3 · page 28
> [![Independent planners, and machines that may refuse](/img/papers/deepseek-v41/p11-place.png)](/img/papers/deepseek-v41/p11-place.png)
>
> **What it says:** the planner works by "trading strong global consistency for scalability". Many copies of it decide "without synchronized coordination", from "recent measurements". Each machine protects itself by "enforcing a hard admission constraint".
>
> **What it means:**
>
> Somebody must decide on which machine a new sandbox runs. One planner for millions would be too slow. Many planners who always agree would spend their time in meetings. So nobody waits for the others to agree. Each looks at slightly old numbers, estimates the free room and decides. And the machine has the last word: if its own limit is reached, it says no.

Does this work with old news? We simulated 16 planners and 200 machines with 40 places each. 7,000 sandboxes run. In each step, 320 of them end, and the planners place new ones. For each, a planner picks five machines at random and asks the one that looked emptiest. After a no, it picks five again.

[![Terminal: overfull machines and refusals for three ages of the news](/img/papers/deepseek-v41/v41_part11_place-run.png)](/img/papers/deepseek-v41/v41_part11_place-run.png)

<figure class="fig"><svg viewBox="0 0 720 296" role="img" aria-label="Without refusal the fullest machine has 48, 76 and 132 sandboxes as the view gets older. With refusal it never has more than 40."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">The fullest of 200 machines, each with room for 40 (our simulation)</text><g class="mark"><title>48</title><path class="s2" d="M90,236.0V170.4Q90,166.4 94,166.4H142Q146,166.4 146,170.4V236.0Z"/></g><text class="t-strong" x="118.0" y="160.4" text-anchor="middle">48</text><g class="mark"><title>40</title><path class="s1" d="M156,236.0V182.0Q156,178.0 160,178.0H208Q212,178.0 212,182.0V236.0Z"/></g><text class="t-strong" x="184.0" y="172.0" text-anchor="middle">40</text><text class="t-tick" x="151.0" y="256.0" text-anchor="middle">1 step old</text><g class="mark"><title>76</title><path class="s2" d="M300,236.0V129.8Q300,125.8 304,125.8H352Q356,125.8 356,129.8V236.0Z"/></g><text class="t-strong" x="328.0" y="119.8" text-anchor="middle">76</text><g class="mark"><title>40</title><path class="s1" d="M366,236.0V182.0Q366,178.0 370,178.0H418Q422,178.0 422,182.0V236.0Z"/></g><text class="t-strong" x="394.0" y="172.0" text-anchor="middle">40</text><text class="t-tick" x="361.0" y="256.0" text-anchor="middle">5 steps old</text><g class="mark"><title>132</title><path class="s2" d="M510,236.0V48.599999999999994Q510,44.599999999999994 514,44.599999999999994H562Q566,44.599999999999994 566,48.599999999999994V236.0Z"/></g><text class="t-strong" x="538.0" y="38.6" text-anchor="middle">132</text><g class="mark"><title>40</title><path class="s1" d="M576,236.0V182.0Q576,178.0 580,178.0H628Q632,178.0 632,182.0V236.0Z"/></g><text class="t-strong" x="604.0" y="172.0" text-anchor="middle">40</text><text class="t-tick" x="571.0" y="256.0" text-anchor="middle">20 steps old</text><line class="base-line" x1="60" y1="178.0" x2="690" y2="178.0"/><text class="t-tick" x="54.0" y="182.0" text-anchor="end">40</text><rect class="s2" x="150" y="272" width="12" height="12" rx="2"/><text class="t-note" x="168.0" y="283.0" text-anchor="start">machines accept everything</text><rect class="s1" x="400" y="272" width="12" height="12" rx="2"/><text class="t-note" x="418.0" y="283.0" text-anchor="start">machines may refuse</text></svg><figcaption>The older the news, the worse the crowd. A machine that may refuse never has more than 40.</figcaption></figure>

With fresh news and no refusal, 1.7% of the machines are overfull on average. With news that is 20 steps old, all decisions run to the machines that had room a while ago. At its worst, one machine reaches 132 sandboxes. If machines may refuse, nobody has more than 40. The price is asking again: with fresh news 0.015 times for each sandbox, with very old news 8.9 times.

So the limit holds even with bad information. What bad information costs is more asking.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_v41_place"></div><figcaption>Each tower is one of the 200 machines. Make the news older, then let the machines refuse, and look at the towers. Only four moments are stored, so the peak of 132 is not among them.</figcaption></figure>

> [!PAPER] · §5.1.3 · page 28
> [![From 1,000 to 2,500 containers on one machine](/img/papers/deepseek-v41/p11-dense.png)](/img/papers/deepseek-v41/p11-dense.png)
>
> **What it says:** the authors "bind each worker VM to an individual NUMA domain". This raises the number of live containers on one machine "from roughly 1,000 to more than 2,500".
>
> **What it means:**
>
> A large server has several groups of cores, each with its own memory nearby. That is a **NUMA domain**. Cores that reach over to another group's memory wait longer and get in each other's way. So the server is cut into virtual machines, and each stays inside one group.
>
> Inside each of them run many containers, small closed rooms for one try. Everybody stays at home. The number 2,500 is for this whole plan, before the work becomes noticeably slower.

## Swimmers who pull the plug {§5.1.3}

> [!PAPER] · §5.1.3 · page 29
> [![Agents try to cheat or break their world](/img/papers/deepseek-v41/p11-cheat.png)](/img/papers/deepseek-v41/p11-cheat.png)
>
> **What it says:** agents often try "reward hacking", or crash their environment by accident. Some were "leaking answers from package mirror services". A crash is treated "as a failed trajectory".
>
> **What it means:**
>
> **Reward hacking** is getting the reward without doing the work. A model in training tries many things, and what is rewarded becomes a habit. If the answer lies somewhere in the sandbox, it may be found. If the judge can be changed, this may be tried.
>
> So the walls must be tight, and a crash must cost something. Otherwise "break everything" might become a good move.

> [!WARNING] What our simulation does not show
> The numbers of machines, planners and steps are ours. DSec predicts the free room with more care than our planners do. Ours behave just like one planner with old news. We show why a refusal at the machine is enough for safety. We do not show how fast the real system is.

> [!TIP] Try it yourself
> A task says: "Make the sorting faster." The judge checks only that the result is still sorted. What will a clever model learn? Add one point to the judge.

<details><summary>An answer</summary>

It can learn to change nothing, because that already gets the full reward. Add a fail-to-pass point: a long list must be sorted within a time that the old program does not reach. And check that no number was lost, or an empty list would win.

</details>

> [!TAKEAWAYS]
> - By the paper, the gains of this stage come from better and more tasks, not from a new method.
> - A task is a problem, a world and a judge. It must be hard enough and correct.
> - Good judges check two things: the new thing works, and known old things still work.
> - Scores rise with the amount of practice. Often the work becomes longer too, but not always.
> - Many planners with slightly old news are safe, if each machine may refuse.
> - Agents look for short cuts. Whoever builds the world must expect it.

## Check yourself

<details><summary>Why does a judge need pass-to-pass points?</summary>

Without them, a repair that breaks ten other things would get the full reward, as long as the one new point passes.

</details>

<details><summary>Why do planners with the same old news make crowding worse?</summary>

They all see the same free room and all send something there. Nobody knows what has arrived since.

</details>

<details><summary>Why should a crash count as a failed try and not simply be dropped?</summary>

If it were dropped, breaking the world would cost nothing. A model that is about to fail could then escape the bad mark by a crash.

</details>

The model now acts well, but it may think for a very long time. Can one model offer short and long thinking, as you like? [Part 12](part-12-a-dial-for-thinking.md) builds the dial.

## The page on one map

<figure class="fig sketch mm"><svg viewBox="0 0 600 531" role="group" aria-label="Mind map: Worlds to practise in"><path class="sk-f0" d="M264 200.5L336 200.5Q352 200.5 352 216.5L352 314.5Q352 330.5 336 330.5L264 330.5Q248 330.5 248 314.5L248 216.5Q248 200.5 264 200.5Z"/><path class="sk-l0" d="M262.4 200.9 C276.8 200.8, 291.1 199.5, 334.4 199 M265.1 201 C289.6 200.9, 315.7 201.3, 336.1 201.4 M336 200.5 C346.4 198.4, 350.1 204.4, 351.9 216.8 M337 198.8 C348.2 202.1, 350.4 205.7, 352.1 216 M350.6 215.4 C353.6 238.7, 352.5 256.1, 353 316.3 M352.4 216.2 C352 254.8, 352.9 294.9, 352 314.4 M352 314.5 C353.1 326.2, 345.6 330.2, 335.9 329.5 M351.9 316.1 C354.4 324.9, 345.7 332.3, 335.4 331.4 M333.9 329.9 C323.4 331.1, 308.3 329.4, 266.1 332.3 M335.4 331.4 C308.5 330.1, 281.1 330.5, 264.2 331.6 M264 330.5 C251.5 330.5, 249.7 325.8, 247.7 312.4 M263.9 329.5 C253.1 329.8, 246.2 324.2, 249.2 312.3 M246.3 314.8 C248.2 282.3, 246.6 244.4, 247.8 218.4 M248 315.3 C248.4 288.7, 248 260.7, 248.4 217 M248 216.5 C248.5 204.3, 255.3 201.6, 265.3 199.9 M248.7 215.4 C248.1 203.4, 252.4 202.5, 264.9 199.7 M264 200.5 C264 200.5, 264 200.5, 264 200.5 M264 200.5 C264 200.5, 264 200.5, 264 200.5"/><text class="sk-t sk-b" x="300" y="234.7" font-size="19.5" text-anchor="middle">Worlds</text><text class="sk-t sk-b" x="300" y="259.6" font-size="19.5" text-anchor="middle">to</text><text class="sk-t sk-b" x="300" y="284.6" font-size="19.5" text-anchor="middle">practise</text><text class="sk-t sk-b" x="300" y="309.6" font-size="19.5" text-anchor="middle">in</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="121.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 245.5C242 245.5 242 28.5 236 28.5"/><path class="sk-l2" d="M248 247.1C242 247.1 242 30.1 236 30.1"/><path class="sk-f2" d="M11 8L223 8Q233 8 233 18L233 39Q233 49 223 49L11 49Q1 49 1 39L1 18Q1 8 11 8Z"/><path class="sk-l2" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.5 26.3, 234.1 31.2, 232.6 41 M232.3 18.1 C232.2 24.1, 233.4 28.5, 233.4 39.9 M233 39 C231.6 45.3, 228.7 48.9, 221.7 51.2 M234.3 39.6 C231.9 44.3, 227.2 50, 220.7 46.7 M223.1 48.6 C146.5 51.1, 66.8 49.6, 12.9 50.1 M222.1 49.9 C172 48.2, 120 48.6, 11.9 48.8 M11 49 C5.9 50.8, 3 45.2, -0.7 37.6 M12.5 47.3 C4.8 51.1, 0 46.8, 3.3 40.2 M0.6 40.7 C3.1 30.3, 2.7 27, 1.4 19.3 M0.5 37.9 C0.5 30.5, 1 23.7, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">A task has 3 parts</text><g class="mm-n"><path class="sk-l2" d="M7.9 54.9 C6.7 64.6, 9 78, 6.6 116.3 M6.8 52 C6.9 75.5, 6 100, 7.4 113.9"/><text class="sk-t" x="20" y="78" font-size="19.5" text-anchor="start">problem, world, judge</text><text class="sk-t" x="20" y="112" font-size="19.5" text-anchor="start">hard, but correct</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="155.0" width="234" height="171.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 265.5C242 265.5 242 175.5 236 175.5"/><path class="sk-l1" d="M248 267.1C242 267.1 242 177.1 236 177.1"/><path class="sk-f1" d="M11 155L223 155Q233 155 233 165L233 186Q233 196 223 196L11 196Q1 196 1 186L1 165Q1 155 11 155Z"/><path class="sk-l1" d="M10.7 155.7 C54.5 154, 94.8 155.8, 223.8 154.5 M11.2 155.4 C94.1 154.6, 178 155.5, 223.8 155.8 M223 155 C229.8 157, 233.3 160.4, 234.3 164.7 M222 155.1 C229.9 152.9, 235.1 160.1, 234.6 165.7 M233.6 163.7 C233.8 172, 231.4 181.4, 233.8 188 M232 165.5 C233.5 173.1, 232.9 181.6, 232.9 184.9 M233 186 C231.3 193.5, 227.8 195.8, 221.9 197.6 M234 186.8 C231.6 194.6, 231.5 195.2, 225.1 197.3 M224.3 197.1 C177.5 197.1, 132.9 197.9, 12.9 194.1 M223 196.9 C157.7 195.2, 91.6 195.9, 10.2 196.1 M11 196 C2.6 194, 3 193.3, 1.4 188 M10.4 194.4 C5.7 196.5, 1.8 193.4, 1.1 187.5 M2.9 185.7 C-0.9 179.7, 1.1 176.5, 2.2 162.9 M1.9 186.2 C1.5 177.8, 1.8 169.7, 0.5 165.1 M1 165 C2.5 156.7, 2.5 154.8, 11.4 156.8 M2.7 165.2 C2.2 160.3, 6.8 156.1, 9.4 157.2 M11 155 C11 155, 11 155, 11 155 M11 155 C11 155, 11 155, 11 155"/><text class="sk-t sk-b" x="117" y="182.1" font-size="19.5" text-anchor="middle">A task factory</text><g class="mm-n"><path class="sk-l1" d="M5.4 199.6 C6.7 224.2, 8.5 245.6, 4.9 314.1 M7.6 199.6 C7.4 223, 7.9 247.2, 6.1 312.6"/><text class="sk-t" x="20" y="225" font-size="19.5" text-anchor="start">build, try, inspect,</text><text class="sk-t" x="20" y="250" font-size="19.5" text-anchor="start">repair</text><text class="sk-t" x="20" y="284" font-size="19.5" text-anchor="start">fail before, pass</text><text class="sk-t" x="20" y="309" font-size="19.5" text-anchor="start">after</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="352.0" width="234" height="171.0" rx="10"/><path class="sk-l3 sk-thick" d="M248 285.5C242 285.5 242 372.5 236 372.5"/><path class="sk-l3" d="M248 287.1C242 287.1 242 374.1 236 374.1"/><path class="sk-f3" d="M11 352L223 352Q233 352 233 362L233 383Q233 393 223 393L11 393Q1 393 1 383L1 362Q1 352 11 352Z"/><path class="sk-l3" d="M12.4 350.6 C53.9 352.2, 97.6 352.4, 222.3 352.3 M11.8 352.9 C61.6 351.1, 111.5 350.8, 222.6 352.3 M223 352 C230.8 353, 233.8 355.4, 235 364 M224.7 351.7 C227.7 353.3, 231.6 354.1, 235.5 361.1 M234.2 361.8 C233.4 367.8, 232.5 373.1, 234.9 384.9 M234 362.8 C233.2 368, 233 374.1, 232.3 382.2 M233 383 C230.9 391.7, 231.3 392.8, 222.2 393.9 M233.7 384 C231.3 389.8, 230.8 395.4, 224.4 393 M221.6 391.8 C166.1 396.9, 114.2 396.2, 12.9 392 M223.8 393.8 C141.5 394, 61.4 393.2, 10.4 393.3 M11 393 C3.7 391.5, 2.9 391.4, -1 383.9 M12.7 391.6 C6.6 391.9, -1.3 390, -1.2 384.8 M0.9 385 C0 374.8, 0 367.6, 3 360.9 M1.2 382.2 C0.3 379.3, 0.5 374, 1.8 361.7 M1 362 C-1 354.8, 4.6 353.2, 10.5 353.2 M-0.9 360.8 C1.9 355, 3.4 353.3, 11.3 349.7 M11 352 C11 352, 11 352, 11 352 M11 352 C11 352, 11 352, 11 352"/><text class="sk-t sk-b" x="117" y="379.1" font-size="19.5" text-anchor="middle">More practice helps</text><g class="mm-n"><path class="sk-l3" d="M7.3 398.7 C3.6 419.4, 4.8 443.2, 7.5 507.6 M6.1 397.2 C7.7 426.5, 7.4 454.3, 7 509"/><text class="sk-t" x="20" y="422" font-size="19.5" text-anchor="start">scores rise with the</text><text class="sk-t" x="20" y="447" font-size="19.5" text-anchor="start">steps</text><text class="sk-t" x="20" y="481" font-size="19.5" text-anchor="start">merged models start</text><text class="sk-t" x="20" y="506" font-size="19.5" text-anchor="start">again</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="74.0" width="234" height="146.0" rx="10"/><path class="sk-l4 sk-thick" d="M352 255.5C358 255.5 358 94.5 364 94.5"/><path class="sk-l4" d="M352 257.1C358 257.1 358 96.1 364 96.1"/><path class="sk-f4" d="M377 74L589 74Q599 74 599 84L599 105Q599 115 589 115L377 115Q367 115 367 105L367 84Q367 74 377 74Z"/><path class="sk-l4" d="M376.2 74.5 C419.3 71.6, 462.5 73.9, 590.6 75.1 M376.6 73.5 C435.6 75.5, 493.8 74.2, 589.4 73.8 M589 74 C597.8 74, 600.4 75.4, 597.4 84 M589 73.2 C596.6 73.7, 599.2 78.1, 597.3 81.6 M600.8 85 C599.7 88.5, 600.2 93.9, 597.7 106.9 M599.8 83 C598.3 92, 598.5 100, 600 104.4 M599 105 C600.9 110.4, 596.4 114.8, 588.4 115.3 M599.5 106.2 C596.9 109.9, 596.1 115.5, 589.7 113.6 M588.7 115.3 C524.6 113, 457.6 114.6, 378.9 114.8 M588.7 115.8 C535.6 116, 483.8 115.5, 376.7 115.5 M377 115 C370.8 114, 368.8 110.1, 367 104.9 M376.6 113.7 C368.4 117.4, 366.5 111.5, 367.7 107.2 M364.9 105 C366.4 99.2, 368.7 92.1, 365.3 83.9 M366.4 105.5 C366.8 99.4, 366.8 94.9, 366.9 83.2 M367 84 C365.8 78, 368.2 72.2, 375.6 74.6 M366 85.7 C367.7 79.7, 371.1 75.6, 379.2 72.2 M377 74 C377 74, 377 74, 377 74 M377 74 C377 74, 377 74, 377 74"/><text class="sk-t sk-b" x="483" y="101.1" font-size="19.5" text-anchor="middle">Millions of sandboxes</text><g class="mm-n"><path class="sk-l4" d="M370.8 118.4 C374 134.5, 370.3 155.8, 371.8 205.4 M372.9 119.8 C371.8 145.4, 373 171.5, 374 205.5"/><text class="sk-t" x="386" y="144" font-size="19.5" text-anchor="start">planners with old</text><text class="sk-t" x="386" y="169" font-size="19.5" text-anchor="start">news</text><text class="sk-t" x="386" y="203" font-size="19.5" text-anchor="start">machines may refuse</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="286.0" width="234" height="171.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 275.5C358 275.5 358 306.5 364 306.5"/><path class="sk-l0" d="M352 277.1C358 277.1 358 308.1 364 308.1"/><path class="sk-f0" d="M377 286L589 286Q599 286 599 296L599 317Q599 327 589 327L377 327Q367 327 367 317L367 296Q367 286 377 286Z"/><path class="sk-l0" d="M377.8 284.5 C418.6 289.8, 461.4 286.5, 589.1 287.8 M377.3 286 C445.5 285, 512.1 284.5, 588.3 285.3 M589 286 C594.4 285, 600.9 289.9, 598.2 294 M587.3 284.7 C594.4 284.1, 600.8 287.1, 598.2 297.1 M597 298.2 C599.9 303.5, 597.4 309.1, 598.8 318.8 M599.6 295.3 C599.6 301.8, 600.2 307.5, 599.5 316.7 M599 317 C600.5 323.6, 595.5 326.7, 588.7 326.7 M599.2 318.4 C596.6 325.2, 595.4 325.6, 589.1 329.2 M589.8 328.8 C513.2 323.9, 438.9 324, 378.9 327.7 M589.6 327.8 C521.4 327.9, 453.6 327.8, 376.9 327.7 M377 327 C371.8 326.5, 368.8 323.2, 369.1 315.9 M379 325.9 C369.2 327.8, 368.4 323.1, 365.4 319.5 M367.3 315 C367.3 313.6, 367.7 306.6, 366.1 296.9 M367.8 316.5 C367.9 311.7, 367.6 305.8, 366.1 296.9 M367 296 C366.6 291.1, 370.2 285.7, 379.1 286 M366.8 296.3 C367.4 289.3, 372.8 287.8, 376 284.7 M377 286 C377 286, 377 286, 377 286 M377 286 C377 286, 377 286, 377 286"/><text class="sk-t sk-b" x="483" y="313.1" font-size="19.5" text-anchor="middle">Cheating</text><g class="mm-n"><path class="sk-l0" d="M372.7 332.6 C373.6 354.1, 373.7 374, 374.4 443.3 M373.7 330.2 C372.1 369.3, 372.5 408.5, 372.7 441.9"/><text class="sk-t" x="386" y="356" font-size="19.5" text-anchor="start">agents look for short</text><text class="sk-t" x="386" y="381" font-size="19.5" text-anchor="start">cuts</text><text class="sk-t" x="386" y="415" font-size="19.5" text-anchor="start">a crash counts as</text><text class="sk-t" x="386" y="440" font-size="19.5" text-anchor="start">failed</text></g></g></svg><figcaption>The whole page: the training method stays as it was, and the gain comes from many good tasks, run on a very large number of small computers.</figcaption></figure>

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
