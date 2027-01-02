---
title: "The Team Chat Test"
description: "Four designs, about 300 messages, five runs: what DeepSeek's experiment shows, why one run without helpers ruins the slowest tasks, and how far you can trust five runs."
part: 7
covers: "§7, §7.1, Figure 12, the results table and its limits"
date: 2027-01-02
tags: [agents, evaluation, ablation, multi-agent, llm]
---

One model got this advice: better hand each piece of work to a helper, and do only small things yourself. In four of five runs, it used helpers. In the remaining one, it found the work "small" and did it alone.

The essay blames that one run for the long tail of slow tasks. This page is about why, and about what the numbers of a small test can tell.

## The test {§7, §7.1}

> [!PAPER] · §7
>
> **What it says:** "The experiments use synthetic workloads and simplified environments, and parts of the setup could be more rigorous, so the results below are indicative only."
>
> **What it means:**
>
> Synthetic means made for the test. No real team wrote these messages. "Indicative" means: take the direction seriously and the exact numbers less so. Few authors say this so clearly about their own test.

Each run sends about 300 messages from a made-up group chat and from GitHub. About 20 are requests for work. The rest is small talk, follow-ups, cancelled requests and test results.

> [!PAPER] · §7.1
>
> **What it says:** "Coding work was simulated by a tool that simply consumes time, so the experiment measures the system's scheduling and coordination, not its ability to execute individual tasks."
>
> **What it means:**
>
> The model is real, and so are its decisions. Only the coding is a clock that runs. So nobody can say from this test that a Super-agent writes better code. It can only say who starts when, and who waits for whom.

Four designs get the same stream:

| Design | Who does the work |
|---|---|
| **Super-agent** | Router and Workers, follow-ups go straight to the Worker |
| **Without pass-through** | the same, but each follow-up goes through the Router |
| **One session, neutral prompt** | one session that **may** use helpers "when appropriate" |
| **One session, delegation-first prompt** | one session that is told to **prefer** helpers, and to "do only small things yourself" |

Note that both single sessions also had a tool for helpers. This is a fair opponent. The question is not "can it delegate?" but "will it?".

## What came out {§7.1, Figure 12}

> [!PAPER] · §7.1 · Figure 12
> [![Requests that arrived and tasks that were finished, over time](/img/papers/deepseek-superagent/fig12-completions.png)](/img/papers/deepseek-superagent/fig12-completions.png)
>
> **What it says:** "Cumulative arrivals of work requests and cumulative completions under each of the four designs (mean of 5 runs; message intervals and work durations scaled by 1/4; model call times not scaled)"
>
> **What it means:**
>
> The black line counts the requests that have come in. Each coloured line counts the tasks that are done. The gap to the right of the black line shows roughly how far the work lags behind. A line that hugs the black one is good.
>
> Blue and green lie on top of each other. Red, the neutral prompt, is late for most of the way and ends at about minute 35. Purple, the delegation-first prompt, starts well and then stays flat for a long time. It makes its last step at about minute 50.

One detail in brackets is easy to miss. The clock of this test runs at two speeds. Messages and coding were squeezed to a quarter of their time, and the model calls were not. So 12.4 minutes here is not 12.4 minutes in a real office, and you also cannot multiply by four.

Now the table. The essay's English version has it as text. The picture is from the Chinese original, with 23.23, 31.77, 6.05 and 10.82 million tokens in the last column.

> [!PAPER] · §7.1 · The results table
> [![The results table of the Chinese original](/img/papers/deepseek-superagent/fig13-table-zh.png)](/img/papers/deepseek-superagent/fig13-table-zh.png)
>
> **What it says:** "Super-agent completes tasks in 12.4 minutes at p50 and 15.7 minutes at p95, markedly faster than Single Session with Subagent tool."
>
> **What it means:**
>
> Each task has its own clock, from the request to the result. The p50 is the middle time. About 95 of 100 tasks take at most the p95. Against the neutral prompt, the middle task needs 39% less time. Against the delegation-first prompt, it needs only 10% less. The large gap to that one is in the slow tasks: 15.7 against 29.0 minutes.

| Design | p50 (min) | p95 (min) | Tokens read from the cache, per run |
|---|---|---|---|
| Super-agent | 12.4 | 15.7 | 23.2 million |
| Without pass-through | 12.6 | 15.5 | 31.8 million |
| One session, neutral | 20.4 | 29.5 | 6.1 million |
| One session, delegation-first | 13.8 | 29.0 | 10.8 million |

{{FIG:results|DeepSeek's results. The dot is the middle task, and the bar reaches to the p95. The two single sessions have a long tail.}}

### The middle, and the tail

Why are 12.4 and 13.8 so close, while 15.7 and 29.0 are not?

> [!PAPER] · §7.1
>
> **What it says:** "With the neutral prompt, the model did not call a subagent in any of the 5 runs. All work ran in the main session, new messages kept interrupting it, and p95 reached 29.5 minutes. With the delegation-first prompt, the model delegated in 4 of the 5 runs."
>
> **What it means:**
>
> In one run of the second kind, the model called the work "small" and did it itself. The prompt allowed this for small things. But what is small? The model had to judge, and everybody behind it had to wait.

{{FIG:rk7_choice|A prompt leaves the choice to the model. The two-level design makes it once, for every task.}}

Let us see what one bad run in five does to the two numbers. We take the simulated morning of [Part 2](part-2-router-and-workers.md). A good run is Router and Workers, and a bad run is one session that does everything. We mix them, and put all 100 tasks into one list.

[![Terminal: p50 and p95 when some of five runs do not delegate](/img/papers/deepseek-superagent/sa_part7_tail-run.png)](/img/papers/deepseek-superagent/sa_part7_tail-run.png)

{{FIG:tail|Our simulation. One run of five without delegation hardly moves the middle, but the p95 jumps from 4.3 to 28.1 minutes.}}

The reason is mostly counting. One run of five holds 20% of the tasks. The p95 cuts off the slowest 5%. In our list, 18 of the 20 tasks of the bad run are slower than every good task. So they fill the last 18 places, and the p95 lands among them. The middle hardly moves, because most tasks still come from good runs, and their times lie close together.

{{SCENE:pp_sa_tail|Our 100 simulated tasks, first in five runs, then in one sorted row. Change the fifth run and watch which of the two lines jumps.}}

$$
\text{share of bad tasks} = \frac{1}{5} = 20\% \; > \; 5\%
$$

So a good middle value and a bad tail together often mean: it works most of the time, and sometimes it does not.

{{FIG:rk7_tail|A simplified picture of one hundred tasks, sorted by time. In our real list, two tasks of the bad run were quick and stand further left.}}

Here lies the main point of the experiment, and it is about **who decides**. In a single session, the model decides each time if it delegates. In the Super-agent, the design has decided already: work goes to a Worker.

## The bill {§7.1}

Nothing is free. Look at the last column again.

**By hand.** The Chinese table gives $$23.23 / 6.05 = 3.84$$. So the Super-agent reads almost four times as many cached tokens as the neutral single session, and $$23.23 / 10.82 = 2.15$$ times as many as the delegation-first one.

In this test, the two-level designs read more than either single session. The essay says so openly: it trades tokens for time. (On the [background page](background-from-a-chat-window-to-an-always-on-agent.md), cutting a session saved tokens. There, the number of steps stayed the same.) These are tokens from the cache, the cheap kind. The essay gives no price in money, and it does not list the other tokens.

And pass-through? Without it, the Router made about 30% more decisions, and all sessions together read $$31.8 / 23.2 - 1 = 37\%$$ more cached tokens. But the tasks were not slower: 12.6 and 12.4 minutes are nearly the same.

> [!PAPER] · §7.1
>
> **What it says:** "So under this workload, pass-through does not make tasks finish faster or better, but it substantially cuts the Router Session's token use and inference overhead."
>
> **What it means:**
>
> The team built a special path, tested it, and reports that it did not save time here. It saved reading and decisions. Such a sentence makes the rest of the page easier to believe.

## How far can we trust it?

Here is what the test leaves open. The first two points are the essay's own, and the others are ours.

1. **The work was a clock.** Nothing is known about the quality of the code.
2. **The messages were made up**, in a simplified environment.
3. **Five runs are few.** One different run can move the p95 by many minutes, as our simulation shows.
4. **The single session had two prompts.** A third one might delegate each time. The essay's claim is that one should not have to search for it.
5. **No range is given** for the numbers. We cannot see how much the five runs differ. We also do not learn how their p95 values were put together.
6. **The essay does not name the model** in this section.
7. **The authors test their own design.** Nobody else has repeated it, as far as we know.

Can 12.4 against 12.6 minutes be luck? Easily. Can 15.7 against 29.0 be luck? The essay traces the long tail to a single run. So the exact size says little.

But one thing needs no statistics: a model **can** decide not to delegate, even with this prompt. It happened.

> [!WARNING] What our own simulation does not show
> Our timers were set by us, and our "bad" runs never use a helper at all. They show how a tail grows. They do not show how often a real model will refuse to delegate.

> [!TIP] Try it yourself
> You run a test 50 times, and one run goes wrong. Each run has 20 tasks, and you put all 1,000 times into one list. Each good task takes 1 minute, and each task of the bad run takes 100. Will you see it in the p95? And in the p99?

<details><summary>The answer</summary>

The bad run holds 2% of the tasks. The p95 cuts off the slowest 5%. It stands outside the bad run and says 1 minute. The p99 cuts off the slowest 1%, and that lies inside the bad 2%. It says 100 minutes.

</details>

> [!WARNING] A common mistake
> "The Super-agent needs 39% less time." That holds for the middle task, against one prompt, with work that was only a clock. Against the other prompt it was 10%.

> [!TAKEAWAYS]
> - Four designs, five runs each. In one run, all four got the same stream of about 300 messages, with about 20 tasks. Coding was only a clock.
> - Super-agent: 12.4 minutes for the middle task, 15.7 for the p95. One session with a neutral prompt: 20.4 and 29.5.
> - Told to prefer helpers, one session had a good middle, 13.8, and a bad p95, 29.0. The essay traces the long tail to one run.
> - The price: almost four times the cached tokens of the neutral session.
> - In this test, pass-through saved tokens and decisions, not time. All numbers are indicative, as the essay says.

## Check yourself

<details><summary>Why does the p95 react to one bad run of five, and the p50 hardly does?</summary>

The bad run holds 20% of the tasks. If nearly all of them are slower than the good ones, the slowest 5% come from it. The middle hardly moves, as long as the good times lie close together.

</details>

<details><summary>What does this test say about the quality of the code?</summary>

Nothing. The coding work was a tool that only lets time pass.

</details>

<details><summary>Why can you not multiply 12.4 minutes by four to get real minutes?</summary>

Only the messages and the work were squeezed to a quarter. The model calls ran at full length.

</details>

The essay says that one Router never reached its limit here. But where is the limit? [Part 8](part-8-can-one-router-keep-up.md) turns up the pressure.

## The page on one map

{{MAP:part-7-the-team-chat-test}}

## The essay and the code

[The essay, §7.1](https://x.com/DeepSeekHarness/status/2116857257245987236) · [the Chinese original with the table](https://mp.weixin.qq.com/s/zoS7GlReWPhfCjENGxXCdg) · [sa_part7_tail.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/deepseek-superagent/sa_part7_tail.py)
