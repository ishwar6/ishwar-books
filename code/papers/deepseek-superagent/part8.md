---
title: "Can One Router Keep Up?"
description: "Why one Router does not drown so quickly when messages come fast: it reads several at once. With DeepSeek's stress test, a formula and our own timing of a small model."
part: 8
covers: "§2.1 (batching), §7.2 and Figure 14"
date: 2027-01-02
tags: [agents, batching, queueing, inference, llm]
---

A bus that leaves with one passenger costs as much as a bus that leaves with twenty. So a busy stop is not a problem for a bus. It is a problem for a taxi.

The filter stops many messages, and pass-through sends others straight to a Worker. The rest needs a decision from one Router, and its model needs seconds for each call. What happens when forty such messages arrive in a minute? This page calls them simply messages.

## The worry, in one line {§2.1}

Say that one call takes 2.5 seconds and handles one message. Then the Router can serve at most $$60 / 2.5 = 24$$ messages a minute. With 30 a minute, six are left over each minute. After ten minutes, sixty wait in line, and the line only grows.

> [!PAPER] · §2.1
>
> **What it says:** "When events arrive in bursts and start to queue at the Router Session, the Triggers that built up during the previous turn are merged automatically and injected together into the next LLM call."
>
> **What it means:**
>
> While the Router thinks about Alice's message, three more come in. The next call does not take only the first of them. It takes all three. They go into the same text, and the model can decide several of them at once. This is called **batching**.

{{FIG:rk8_bus|The bus takes everybody who waits at the stop. The more people wait, the less each one costs.}}

Nobody has to switch this on. When it is quiet, each message travels alone and quickly. When it gets busy, the groups grow by themselves.

{{SCENE:pp_sa_bus|Two Routers get the same messages for one minute. The back one takes one on each ride, the front one takes everybody who waits. Raise the load.}}

## Why a group costs so little {§2.1}

> [!PAPER] · §2.1
>
> **What it says:** "Triggers merged into one LLM API call are computed in parallel during Prefill, so the time per request grows much more slowly than the batch size."
>
> **What it means:**
>
> A model call has two phases. In **prefill**, it reads the whole input, many tokens side by side. In **decode**, it writes the answer, one token after another. The Router reads a lot and writes little: "message 42 goes to Worker 3". Three more messages make the reading longer, and reading is the quick phase.

The [first page on inference](/writings/llm-inference-1-prefill-and-decode/) shows these two phases in detail.

Can we see it on a small machine? We took a model with 1.5 billion weights on a Mac and gave it a long instruction, already in its cache. Then it had to read 1, 2, 4, up to 32 new messages in one call, and write eight tokens.

[![Terminal: the time of one call with 1 to 32 messages](/img/papers/deepseek-superagent/sa_part8_batch-run.png)](/img/papers/deepseek-superagent/sa_part8_batch-run.png)

{{FIG:measured|Our measurement. Thirty-two times the messages take 2.4 times the time. The work for each message falls from 169 to 13 milliseconds: the time of the call, divided by the messages in it. Each message still waits for the whole call.}}

> [!WARNING] What this measurement does not show
> We always wrote eight tokens. A real Router writes more when it has more to decide. We also did not check if the small model answers **correctly** with 32 messages in one text. The essay names this as a limit: a model can handle only so many Triggers accurately in one turn.

## DeepSeek turns up the pressure {§7.2, Figure 14}

The team tested its Router alone. The Router used a real model, and the Workers were only stand-ins. Then they raised the stream from about 1 to about 40 messages a minute that need a decision.

> [!PAPER] · §7.2 · Figure 14
> [![Batch size and times of the Router at rising load](/img/papers/deepseek-superagent/fig14-batching.png)](/img/papers/deepseek-superagent/fig14-batching.png)
>
> **What it says:** "Batch size, time per request, and amortized inference time per decision for the Router Session at different Trigger arrival rates"
>
> **What it means:**
>
> On the left, the blue line is the size of a group. It climbs from 1.0 to 2.8. The orange line is the time of one call. It climbs too, but less: from 2.5 to 3.9 seconds.
>
> On the right is the model time for each **decision**, shared out over the group. The essay says "amortized". It falls from 6.4 to 1.6 seconds. Under pressure, the Router needs a quarter of the time for each decision.

### A small riddle

At the lowest load, one call takes 2.5 seconds and one decision takes 6.4. How can a decision take longer than a call?

The essay gives the answer: one decision can need several calls. The Router may look something up first, [as in Part 4](part-4-what-goes-into-the-window.md), and then decide.

How many calls? The essay does not say. We can make a rough guess if we **assume** that all groups have the same size and stay together until they are decided. If a group needs $$k$$ calls of $$T$$ seconds for $$B$$ messages, then:

$$
\text{time for each decision} = \frac{k \, T}{B}
\qquad \Rightarrow \qquad
k = \frac{B \times \text{time for each decision}}{T}
$$

**By hand.** At low load: $$k = 1.0 \times 6.4 / 2.5 \approx 2.6$$ calls. At high load: $$k = 2.8 \times 1.6 / 3.9 \approx 1.1$$ calls.

So under our assumption, larger groups alone would not explain the whole fall from 6.4 to 1.6. The Router would also need fewer calls for each group when it is busy. But real groups differ and may not stay together, and the essay does not mention this. Take it as a question, not as a result.

## The load sets its own balance

Why is the group not much larger at 40 messages a minute? Let us build the smallest model of a busy Router.

We need the time of a call with $$b$$ messages. We draw a straight line through the essay's two points, 2.5 seconds for a group of 1.0 and 3.9 seconds for 2.8:

$$
T(b) = a + c \, (b - 1), \qquad a = 2.5, \qquad c = \frac{3.9 - 2.5}{2.8 - 1.0} \approx 0.778
$$

Now comes the idea. If the Router is always busy, the next group is exactly what arrived during this call. With $$\lambda$$ messages per second, that is $$\lambda \, T(b)$$. In balance, the next group is as large as this one:

$$
b = \lambda \, T(b) = \lambda \, \bigl( a + c \, (b - 1) \bigr)
$$

Bring $$b$$ to one side:

$$
b = \frac{\lambda \, (a - c)}{1 - \lambda \, c}
$$

| Symbol | Meaning |
|---|---|
| $$b$$ | messages in one group |
| $$\lambda$$ | messages that arrive each second |
| $$a$$ | seconds for a call with one message |
| $$c$$ | extra seconds for each further message |

**By hand.** At 40 messages a minute, $$\lambda = 40 / 60 = 2/3$$. Above the line: $$2/3 \times (2.5 - 0.778) \approx 1.148$$. Below it: $$1 - 2/3 \times 0.778 \approx 0.481$$. So $$b \approx 1.148 / 0.481 \approx 2.4$$ messages.

{{FIG:rk8_balance|A larger group takes longer, and during a longer call more messages arrive. The two meet at one size.}}

Look at the line below the fraction. When $$\lambda c$$ reaches 1, it becomes zero and the group grows without end. That is the limit of this small model: $$60 / 0.778 \approx 77$$ messages a minute. If a group may hold at most 20 messages, as in our simulation, the limit is about 69. Without groups it was 24.

### The same Router, with and without groups

We simulated both, with messages at random times:

[![Terminal: waiting time with batching and one by one](/img/papers/deepseek-superagent/sa_part8_queue-run.png)](/img/papers/deepseek-superagent/sa_part8_queue-run.png)

{{FIG:waits|Our simulation. Messages arrive for 20 minutes, then the line is worked off. One by one, the line explodes above 24 messages a minute. In groups, the time until the answer rises from 2.5 to 6.2 seconds.}}

At 40 a minute, the simulated group has 2.44 messages, and our formula says 2.38. At 30 a minute, it is 1.71 against 1.41. The formula is worse there, because it assumes that the Router never rests. At 30 a minute it does rest sometimes, and random messages come in clumps.

> [!WARNING] What this simulation does not show
> Our line has only two measured points, and both are DeepSeek's. Each group gets one call, so the several calls for one decision are missing. DeepSeek measured a group of 2.8 at about 40 a minute, and we get 2.44. Do not read 77 a minute as a promise for a real Router.

## So is one Router enough?

> [!PAPER] · §7.2
>
> **What it says:** "So at our current team size, there is no need to shard the Router layer prematurely at the cost of global context continuity."
>
> **What it means:**
>
> To shard means to cut one Router into several, each for a part of the messages. Together they can handle more, but the finer the cut, the less they share. The team says: for us, one is enough, so we keep the one memory.

Note the words "our current team size". They do not say how large that is. The test stops at about 40 messages a minute. The essay does not report how long messages waited there, or where the limit is.

> [!TIP] Try it yourself
> Take $$a = 2.5$$ and $$c = 0.5$$. Groups may be as large as they like. How large is a group in balance at 60 messages a minute? And at which load does this Router drown?

<details><summary>The answer</summary>

$$\lambda = 1$$ per second. $$b = 1 \times (2.5 - 0.5) / (1 - 0.5) = 4$$ messages. Check: a call with 4 takes $$2.5 + 0.5 \times 3 = 4$$ seconds, and 4 messages arrive in 4 seconds. It drowns at $$\lambda = 1 / 0.5 = 2$$ per second, 120 a minute.

</details>

> [!WARNING] A common mistake
> "A busy Router answers each message faster." The work for each message falls, but the time until the answer grows: from 2.5 to 6.2 seconds in our simulation. What batching prevents is the long line. Without it, 40 messages a minute need 374.9 seconds on average until the answer. And the longer the rush lasts, the worse it gets.

> [!TAKEAWAYS]
> - Messages that wait during one call go together into the next one.
> - Reading many messages at once is cheap. In our measurement, 32 messages took 2.4 times as long as one.
> - DeepSeek raised the load from about 1 to about 40 messages a minute. The group grew from 1.0 to 2.8. The model time for each decision fell from 6.4 to 1.6 seconds.
> - In our model of a Router that never rests, a group is as large as the number of messages that arrive during one call.
> - The team says that one Router is enough for its size. The limit is not reported.

## Check yourself

<details><summary>Why does a long input cost less time than a long answer?</summary>

The model reads its input in parallel. It writes the answer one token after another.

</details>

<details><summary>How can one decision take 6.4 seconds if a call takes 2.5?</summary>

One decision may need several calls, for example to look something up first.

</details>

<details><summary>What happens without batching at 30 messages a minute?</summary>

The Router serves only 24 a minute. Six more wait after each minute, and the line never ends.

</details>

The design works on a small scale, inside one trusting team. What is still missing? [Part 9](part-9-open-problems-and-the-agents-you-know.md) is the honest list.

## The page on one map

{{MAP:part-8-can-one-router-keep-up}}

## The essay and the code

[The essay, §2.1 and §7.2](https://x.com/DeepSeekHarness/status/2116857257245987236) · [sa_part8_batch.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/deepseek-superagent/sa_part8_batch.py) · [sa_part8_queue.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/deepseek-superagent/sa_part8_queue.py)
