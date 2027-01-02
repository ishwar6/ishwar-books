---
title: "Teams of Models, and What Could Still Go Wrong"
description: "Several copies of V4.1 work on one job. We find the chain that decides the time, see why ten helpers can be worse than five, and read what the authors worry about."
part: 15
covers: "§5.3.5, §6, Figure 10"
date: 2027-01-02
tags: [deepseek, multi-agent, critical-path, limitations, llm]
---

One evening, the archive gets an order that is too large for one person. A whole catalogue, by tomorrow.

Mira calls three colleagues. You write the part that reads the old cards, she says to the first. (Programmers call this a **parser**.) You write the reports. You write the tests. And I will look at everything at the end.

By midnight they are done. But not four times as fast, and Mira wonders why. Two of them had coffee for an hour.

## A lead and its helpers {§5.3.5}

> [!PAPER] · §5.3.5 · page 35
> [![How a team of agents works](/img/papers/deepseek-v41/p15-team.png)](/img/papers/deepseek-v41/p15-team.png)
>
> **What it says:** "a lead agent" can create helpers. Each starts in "fresh mode without lead history", or with a copy of what the lead has seen. All share one folder, so changes are "immediately visible to one another". Tasks stand on "a shared task board".
>
> **What it means:**
>
> Every member of the team is the same model, V4.1-Flash. What differs is the task and the history. They send letters to each other, and a letter is read at the next step of work.
>
> A fresh helper has its task and the shared files, but must be told everything else. A helper with a copy knows the story up to this moment, and carries it along.

{{FIG:rk15_team|All helpers see the same files. Only the lead may interrupt somebody.}}

## The chain that decides {§5.3.5}

When is teamwork good? Not when everybody is busy. It is good when the job is done well and sooner. So how do you measure the time?

> [!PAPER] · §5.3.5 · page 36
> [![The reward for teams](/img/papers/deepseek-v41/p15-reward.png)](/img/papers/deepseek-v41/p15-reward.png)
>
> **What it says:** the reward has three parts: the result, "a collaboration bonus", and "a derived-latency penalty". The derived time comes from a graph of events, by "taking the length of the critical path".
>
> **What it means:**
>
> Why not simply look at the clock? Because the clock also measures how full the servers are today. That is not the fault of the team. So the time is **calculated**: from the tokens that were read and written, at fixed speeds, and from the time of the tools.

Each event has a cost:

$$
\text{cost} = \frac{\text{tokens read}}{\text{reading speed}} + \frac{\text{tokens written}}{\text{writing speed}} + \text{time of the tools}
$$

The paper says this in words. It does not give the speeds. We take 10,000 tokens in a second for reading and 50 for writing. For the event "reports", with 30,000 tokens read, 42,000 written, and 237 seconds of tools:

$$
\frac{30{,}000}{10{,}000} + \frac{42{,}000}{50} + 237 = 3 + 840 + 237 = 1{,}080 \text{ seconds} = 18 \text{ minutes}
$$

Now the waiting. An event can start when everything that it needs is ready. If it needs nothing, it starts at 0. So it ends at:

$$
\text{end} = \text{cost} + \max(\text{ends of all events it waits for})
$$

This "max" is the whole secret. In our job, the plan ends at 100 seconds. Then the three helpers start. They end at 700, 1,180 and 400 seconds. The review needs all three, so it starts at the largest number, 1,180. With its own 360 seconds it ends at 1,540.

{{FIG:plan|The reports take the longest. Parser and tests finish early, and that changes nothing.}}

[![Terminal: five events, the longest way, and the number of helpers](/img/papers/deepseek-v41/v41_part15_teams-run.png)](/img/papers/deepseek-v41/v41_part15_teams-run.png)

One agent would need the sum of all events: 41 minutes. The team needs the longest way from start to end: plan, reports, review. That is 26 minutes. This way is called the **critical path**.

You can see what the penalty teaches. To make the parser faster brings nothing. (The "collaboration bonus" in the box works the other way: it pays for handing out work and for messages.) To split the reports would help. And to ask each other ten questions in a row makes the path longer.

{{SCENE:pp_v41_teams|The five events as blocks in time. Make one of them shorter, and see whether the end moves.}}

## Why not fifty helpers?

If three are good, are fifty better? Each helper must be told what to do, and somebody must check the result. Say a job has 20 minutes that only one can do and 120 that can be shared. The lead briefs one helper after the other, 4 minutes each. Then the $$k$$ helpers share the 120 minutes equally. With at least one helper, the time is:

$$
T(k) = 20 + 4k + \frac{120}{k}
$$

| Helpers | 2 | 4 | 5 | 6 | 8 | 16 | 24 |
|---|---|---|---|---|---|---|---|
| Minutes | 88 | 66 | 64 | 64 | 67 | 92 | 121 |

{{FIG:curve|First the sharing wins. Then the briefings eat up what was gained.}}

Alone, without briefings, it takes $$20 + 120 = 140$$ minutes. The best team has 5 or 6 helpers. With 24, it takes nearly as long as alone. This formula is ours and not the paper's. But it shows why a model must learn when to call for help, and when not.

## Does it work? {§5.3.5}

> [!PAPER] · Figure 10 · page 36
> [![Figure 10: teams against single agents, for different time limits](/img/papers/deepseek-v41/p15-figure10.png)](/img/papers/deepseek-v41/p15-figure10.png)
>
> **What it says:** the results of "single-agent and multi-agent configurations" for time limits from 1 to 20 hours.
>
> **What it means:**
>
> Each step to the right gives more time, here in real hours. The solid line is the team, the dashed line one agent. In ProgramBench (left), an agent gets a finished program without its source, and writes the program again. A try counts if it reaches a score of at least 95%.
>
> The authors kept only the 172 tasks whose own solution passes at least 95% of the hidden tests. So do not compare these numbers with other results for ProgramBench. With 8 hours, the team reaches 30.04% and the single agent 20.39%.
>
> The right box has long software tasks that need no GPU, and shows the average score of five tries. In both boxes the team is ahead at each time limit.

There is a small thing to notice. On ProgramBench, both lines go down a little from 8 to 12 hours. You might expect that more time never hurts. But only the last state of the work counts, and it can also be changed for the worse. Or it is chance. The paper does not explain it.

Is the lead itself chance? The paper plans 3 tries for each of 172 tasks, so 516 for each side. The published percentages fit 155 successes in 516 tries, and 105 in 515. By the formula from [Part 14](part-14-results.md), the two errors are 2.02 and 1.78 points. If all tries were independent, the error of the difference would be $$\sqrt{2.02^2 + 1.78^2} \approx 2.69$$. Then the lead of 9.7 points would be 3.6 times its error.

But there are up to three tries for each task, and those are alike. If they always agreed, only a third of the tries would count, and the error would grow by $$\sqrt 3$$. Then the lead would be about 2.1 times its error.

Another fact works the other way: both sides solve the same tasks, and this can make the difference more certain. To know, one would need the result of each task, and the paper does not print them. The next box gives one more reason for care.

> [!PAPER] · §5.3.5 · page 36
> [![The results are preliminary](/img/papers/deepseek-v41/p15-perf.png)](/img/papers/deepseek-v41/p15-perf.png)
>
> **What it says:** the results "are preliminary". The authors compare "the strongest observed multi-agent configurations with the strongest available single-agent baselines".
>
> **What it means:**
>
> Of several team settings, the best one is shown. If you try ten and show the best, a little luck is always included. And a team can use more tokens than one agent in the same time. The figure shows hours and not tokens, so we do not know what the lead costs.

## What the authors worry about {§6}

Good papers say where they may be wrong. This one does it on the last page of its main text.

> [!PAPER] · §6 · page 37
> [![Robustness boundaries that are not fully known](/img/papers/deepseek-v41/p15-limits.png)](/img/papers/deepseek-v41/p15-limits.png)
>
> **What it says:** the new design creates "robustness boundaries that have yet to be fully characterized". "No finite test suite can cover" everything. Two things may still cause harm: "potential selection errors in CSA2" and "approximate state reconstruction".
>
> **What it means:**
>
> You know both of them. The first is from [Part 4](part-4-one-memory-for-many-layers.md): several layers share one choice of cards. If it misses the important card, all of them miss it. The second is from [Part 5](part-5-only-the-last-128.md): windows are made again from the last 128 tokens. The lower half does this when they are lost, and the upper half at every reading.
>
> The first of these tokens cannot see the older ones through their window, only through the far memory. So the result is not quite the same.

{{FIG:rk15_edges|In the tests, no systematic harm was seen. That is not a promise for each case.}}

> [!PAPER] · §6 · page 37
> [![A gap remains on the hardest tasks](/img/papers/deepseek-v41/p15-gap.png)](/img/papers/deepseek-v41/p15-gap.png)
>
> **What it says:** "a performance gap remains on the most challenging tasks". Near equality in scores "does not imply that the model matches the frontier capabilities".
>
> **What it means:**
>
> This fits what we counted in [Part 14](part-14-results.md). If a test is nearly solved by all, it hardly shows who is stronger. You need harder tests for that, and in some of them the lead of others is large.

> [!PAPER] · §6 · page 37
> [![What comes next](/img/papers/deepseek-v41/p15-next.png)](/img/papers/deepseek-v41/p15-next.png)
>
> **What it says:** further progress needs "data, model capacity, and RL" together. And the authors want "model–harness co-design".
>
> **What it means:**
>
> In [Part 14](part-14-results.md), the same model got between 65.5% and 74.2% on DeepSWE, with different programs around it. So it makes sense to build both together.

## The whole series in one view

Fifteen pages ago, a memory was too large. This is what each idea did:

| Idea | What changes | Where |
|---|---|---|
| The upper half borrows from the lower half | reading a long text needs half of the work | [Part 3](part-3-read-with-half-the-model.md) |
| Layers share their lists | fewer things to keep | [Part 4](part-4-one-memory-for-many-layers.md) |
| Windows are made again | nothing of them on the disk | [Part 5](part-5-only-the-last-128.md) |
| Four bits for each number of an entry | an entry takes half the room | [Part 6](part-6-four-bits-for-the-memory.md) |
| One walk through the stream | less traffic | [Part 7](part-7-read-the-stream-once.md) |
| Tables and guesses | cheap facts, several words at once | [Part 8](part-8-look-up-and-guess-ahead.md) |
| Balanced steps | large tables learn with less storage | [Part 9](part-9-balanced-steps-for-big-tables.md) |

The common thread is three questions for each thing that you store. Will somebody need it? Does somebody else have it already? Can it be made again?

> [!WARNING] What our examples do not show
> The job, the speeds and the minutes for a briefing are ours. Real helpers do not finish their parts without errors, and their changes can collide in the shared folder. Our error calculation uses counts that fit the published percentages. The paper does not print the counts themselves.

> [!TIP] Try it yourself
> In our job, the reports are split between two helpers, 9 minutes each. What is the new critical path, and how long is it?

<details><summary>The answer</summary>

Now the parser is the slowest, with 10 minutes. The path is plan, parser, review: $$100 + 600 + 360 = 1{,}060$$ seconds, so about 18 minutes. To split the reports further would bring nothing.

</details>

> [!TAKEAWAYS]
> - A team is a lead with helpers that share files, a task board and letters.
> - The longest chain of waiting decides the time. To speed up work beside it does not help.
> - Each helper needs a briefing, so there is a best size for a team.
> - In the first results, teams are ahead at each time limit. The best settings were chosen, and the tokens are not shown.
> - The authors name two open risks: a wrong shared choice, and windows that are only nearly the same.

## Check yourself

<details><summary>Why does the training not use real minutes?</summary>

Real minutes depend on how busy the servers are. The same work would get a different reward on a quiet and on a busy day.

</details>

<details><summary>A helper becomes twice as fast, and the job is not done sooner. Why?</summary>

Another chain is still just as long, and everybody waits for it. Usually this means that the helper was not on the critical path.

</details>

<details><summary>Why is "we saw no harm" weaker than "there is no harm"?</summary>

Tests cover only cases that somebody thought of. A rare kind of text can hit exactly the weak point that no test contains.

</details>

This was the last part. If you want to see where it all began, go back to [Part 1](part-1-the-big-idea.md). The numbers there will now look like old friends.

## The page on one map

{{MAP:part-15-teams-and-limits}}

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)
