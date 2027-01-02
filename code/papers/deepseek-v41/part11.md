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

{{FIG:rk11_task|If one of the three is broken, the model learns the wrong thing.}}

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

{{FIG:factory|The steps of the factory. Each arrow back means: not good enough yet.}}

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

{{FIG:rk11_split|The dashed line separates what must live long from what may be stopped.}}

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

{{FIG:full|The older the news, the worse the crowd. A machine that may refuse never has more than 40.}}

With fresh news and no refusal, 1.7% of the machines are overfull on average. With news that is 20 steps old, all decisions run to the machines that had room a while ago. At its worst, one machine reaches 132 sandboxes. If machines may refuse, nobody has more than 40. The price is asking again: with fresh news 0.015 times for each sandbox, with very old news 8.9 times.

So the limit holds even with bad information. What bad information costs is more asking.

{{SCENE:pp_v41_place|Each tower is one of the 200 machines. Make the news older, then let the machines refuse, and look at the towers. Only four moments are stored, so the peak of 132 is not among them.}}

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

{{MAP:part-11-worlds-to-practise-in}}

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
