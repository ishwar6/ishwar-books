---
title: "Act Early, and Keep Talking"
description: "An agent that fixes a bug before anybody asks, and answers you while its tests still run. With two small agent loops that we ran for real."
part: 5
covers: "§3.4, §4, §4.1, §4.2 and Figures 9 and 10"
date: 2027-01-02
tags: [agents, speculative-execution, async, full-duplex, llm]
---

A good waiter brings water before you ask. And while the kitchen cooks your soup, the same waiter takes the order of the next table.

Two habits make that waiter feel quick. They start early, and they never stand in front of the oven. An agent can learn both.

## Start before you are asked {§3.4}

> [!PAPER] · §3.4
>
> **What it says:** "Based on environmental signals, the agent starts work in the background before it knows whether the result will be used."
>
> **What it means:**
>
> Somebody writes that the page is broken. Nobody has said "fix it" yet. The agent begins anyway, quietly. If people ask for the fix, it may already be there, or they wait only for the rest of the work. If nobody needs it, it goes into the bin, and nobody was disturbed.
>
> Processors do this all the time. They guess which way a program will go and calculate ahead. A wrong guess is thrown away. The name for it is **speculative execution**.

> [!PAPER] · §3.4 · Figure 9
> [![The group still discusses, and the fix is already there](/img/papers/deepseek-superagent/fig09-acting-ahead.png)](/img/papers/deepseek-superagent/fig09-acting-ahead.png)
>
> **What it says:** "Speculative execution example: while the group is still discussing a solution, the Super-agent has already opened a Pull Request with a fix in the background"
>
> **What it means:**
>
> Tildes in the answers of a model, as in "10~20", can be taken as a sign to cross out text. People discuss: should the model learn another habit, or should the display change? Meanwhile, the agent has finished the smaller repair. User B then asks for the reason, and gets one.
>
> So the people still decide. But they now judge a finished thing and not an idea.

The team gave its agent a rule for this, called "silently reproduce and fix". Under this rule, there are two conditions before it may speak. It must have **seen** the error itself. And it must have a **simple** repair. In every other case it stays quiet.

### What does a guess cost?

{{FIG:rk5_ahead|Starting early turns the waiting time into working time. A wrong guess costs work, but nobody's patience.}}

Let the work take $$W$$ minutes. Let $$p$$ be the chance that somebody really wants the result. Work that starts at once is done for every report, wanted or not. So each **wanted** result costs, on average:

$$
\text{work for each wanted result} = \frac{W}{p}
$$

**By hand.** A fix takes 20 minutes. If people want half of all fixes, each wanted fix costs $$20 / 0.5 = 40$$ minutes of machine work. If they want one in ten, it costs 200.

And what do people gain? Without the guess, they ask and then wait 20 minutes. With it, the work has a head start as long as the time until they ask. We simulated 20,000 reports for each row. The time until somebody asks is random: 30 minutes on average, often much less, and sometimes far more (an exponential distribution). If they ask after $$t$$ minutes, they wait $$20 - t$$, or nothing if the fix is ready.

[![Terminal: waiting time and work when the agent starts at once](/img/papers/deepseek-superagent/sa_part5_ahead-run.png)](/img/papers/deepseek-superagent/sa_part5_ahead-run.png)

{{FIG:ahead|Our simulation. The wait falls from 20 minutes to between 5 and 6. The total work is the same in every row. The fewer fixes are wanted, the more work stands behind each wanted one.}}

Is this a good trade? That depends on what machine time costs you. But the picture helps to understand the two strict conditions. A silent wrong guess costs only machine time. A wrong guess that **speaks** also costs attention, and attention is what the whole design wants to save.

> [!WARNING] What this simulation does not show
> The 20 and 30 minutes are ours, and machine work has no price here. The simulation also assumes that each fix is right. And it draws the chance and the time until somebody asks independently. In truth, a quick but wrong repair costs a reviewer's time.

## Never stand in front of the oven {§4, §4.1}

Alice writes: "Run all the tests." That takes ten minutes. After one minute she asks: "Is the font task done?" When does she get her answer?

> [!PAPER] · §4.1
>
> **What it says:** "In a classic ReAct loop, when the model makes a synchronous run() tool call, the loop blocks until the tool finishes and returns its final result. Until then, the session cannot respond to anything new from the user."
>
> **What it means:**
>
> In the normal loop, a tool call is like a phone call: you hold the line until the other side is done. Alice's second question waits nine minutes, although the answer is one word.

{{FIG:rk5_oven|On the left, the cook watches the oven until it rings. On the right, the cook sets a timer and talks to the guests.}}

The repair is small. Swap `run()` for `start()`:

- `start()` begins the work and answers at once: "Started".
- The loop goes on and reads the next message.
- When the tool is done, its result arrives **as one more message**.
- `stop()` ends a command that takes too long.

> [!PAPER] · §4.1 · Figure 10
> [![A blocking loop above, an asynchronous loop below](/img/papers/deepseek-superagent/fig10-async-react.png)](/img/papers/deepseek-superagent/fig10-async-react.png)
>
> **What it says:** "Classic and asynchronous ReAct loops compared: an asynchronous call returns a Started notice immediately, and the session can still respond to new messages while background tools run"
>
> **What it means:**
>
> Look at the gap in the upper row. That is the time in which nobody gets an answer. In the lower row, the second message sits exactly in this gap and is answered there.

> [!DEFINITION] Full-duplex
> Both sides can speak at any time, as on the telephone. Half-duplex is like a walkie-talkie: one speaks, and the other must wait.

### We run both loops

We wrote both loops with Python's `asyncio` and ran them, one after the other. The loops are real. The tool and the model are stand-ins: timers of 6 and 0.3 seconds. The second message comes after 2 seconds.

[![Terminal: a blocking loop and a full-duplex loop, second by second](/img/papers/deepseek-superagent/sa_part5_duplex-run.png)](/img/papers/deepseek-superagent/sa_part5_duplex-run.png)

{{FIG:timeline|Our run, drawn to scale. The second message waits 4.9 seconds in the blocking loop and 0.3 seconds in the other. The answer to message 1 comes at the same moment in both.}}

Where do the 4.9 seconds come from? The tool starts at 0.3 seconds and ends at 6.3. Message 2 came at 2.0, so it waits 4.3 seconds for the tool. Then the model answers message 1 and message 2, each in 0.3 seconds: $$4.3 + 0.3 + 0.3 = 4.9$$.

{{SCENE:pp_sa_duplex|The seven seconds of our run on a round track. The ball is message 2. Change run() to start() and see how far it has to travel.}}

The last point matters. The tests do not finish sooner. In this run, full-duplex makes only the **conversation** faster.

How long does a message wait in a blocking loop? If the tool runs for $$D$$ seconds, and the message comes $$t$$ seconds after its start, it waits $$D - t$$ until the tool ends. If it can come at any moment with equal chance, the mean is:

$$
\text{mean wait} = \frac{D}{2}
$$

**By hand.** A ten-minute test costs an unlucky message 5 minutes on average. Model time comes on top in both loops.

Does a new message interrupt the model in the middle of a sentence? No. The essay says that it is handled "as soon as the current inference step ends". So the agent can turn to it after the rest of one model call. The full answer may still need more calls. In our run the model was idle, so only its own call was left.

> [!PAPER] · §4.1
>
> **What it says:** "DeepSeek Harness already implements this asynchronous task mechanism, but it is not yet enabled by default."
>
> **What it means:**
>
> This is a sentence about a product, and such sentences age quickly. The English essay says it on 1 November 2026.

The open prototype goes a middle way. For its main session and its Workers, a shell command that is not done after five seconds moves to the background by itself.

## Say it the way the room expects {§4.2}

The Worker has found the null pointer. It has 300 lines of notes. What should appear in the group chat?

> [!PAPER] · §4.2
>
> **What it says:** "One simple, effective hard rule we have verified is a cap of 100 words per reply."
>
> **What it means:**
>
> "Please be brief" is a wish, and a model may forget it. A number can be checked by code. The essay says that the team verified the rule. It does not show how.

The prototype does check it by code. A chat message with more than 100 words is refused, and the model has to write it again. It is also told not to cut the text into several messages.

The essay sorts the channels into two kinds. In our words:

| | Chat | GitHub, email, documents |
|---|---|---|
| What fits | one short result, one clear question | the background, the change, the proof |
| When to notify people | only if somebody must decide or approve | the essay gives no general rule |

So a finished job that needs a review gives two texts. In the chat: "Found it. The fix is in pull request 128, please review." In the pull request: what was broken, why, what changed, and how it was tested.

> [!TIP] Try it yourself
> A tool runs for 90 seconds. Messages arrive at random moments. How long do they wait on average for the tool in a blocking loop? And what does an agent pay for each wanted result, if it starts 12-minute jobs early and 3 of 10 are wanted?

<details><summary>The answer</summary>

45 seconds. And $$12 / 0.3 = 40$$ minutes of work for each wanted result.

</details>

> [!WARNING] A common mistake
> "Full-duplex means that the model thinks about two things at once." It still makes one call after another. Only the **tools** run next to it. Two thoughts at once need two sessions, and that is what the Workers are for.

> [!TAKEAWAYS]
> - Acting ahead trades machine work for waiting time. Each wanted result costs W / p.
> - Under the team's rule, it only speaks if it has seen the error and has a simple repair.
> - start() in place of run() frees the conversation. The tool itself is not faster.
> - In our run, the second message waited 0.3 seconds and not 4.9.
> - Chat gets one short result. GitHub gets the full story. A limit of 100 words can be checked by code.

## Check yourself

<details><summary>Why is a silent wrong guess better than a loud one?</summary>

It costs machine time, but nobody had to read or answer anything.

</details>

<details><summary>How does the result of a start() call come back?</summary>

As a new message in the session, like a message from a person.

</details>

<details><summary>What is still blocking in a full-duplex loop?</summary>

The model call that is running now. A new message waits until it ends.

</details>

All this assumes that the agent is there. But at six, Alice closes her laptop. [Part 6](part-6-never-offline.md) shows how the agent stays online, and which jobs must wait for the laptop.

## The page on one map

{{MAP:part-5-act-early-and-keep-talking}}

## The essay and the code

[The essay, §3.4 and §4](https://x.com/DeepSeekHarness/status/2116857257245987236) · [the open prototype](https://github.com/deepseek-ai/dsh-superagent-prototype) · [sa_part5_duplex.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/deepseek-superagent/sa_part5_duplex.py) · [sa_part5_ahead.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/deepseek-superagent/sa_part5_ahead.py)
