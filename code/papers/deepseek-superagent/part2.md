---
title: "One Router, Many Workers"
description: "How a Super-agent splits one agent into two levels, so that the talk stays in one place and the work runs side by side. With a simulated morning of 300 messages."
part: 2
covers: "§2, §2.1, §2.2 and Figure 4"
date: 2027-01-02
tags: [agents, multi-agent, orchestration, sessions, llm]
---

A good hotel has a front desk. Guests talk to one person there. That person does not clean rooms and does not repair the lift. They listen, they remember, and they send the right colleague.

Why does nobody let the same person do all of it? Because the phone would ring while they stand on a ladder.

On [the last page](part-1-the-attention-ceiling.md) we decided to hide the sessions inside one agent. Now we must choose how to cut it.

## Two simple designs, and why both fail {§2}

> [!PAPER] · §2
>
> **What it says:** "Routing every event to one session gives the most continuous context, because that session sees everything. But a ReAct loop runs one step at a time, which caps how fast a single session can work: tasks take a long time and throughput stays low."
>
> **What it means:**
>
> Design one: everything goes into one session. It knows the whole story of the morning. But it holds one hammer. While it looks for the blank page, the font settings wait. And both stories lie mixed in one history.

> [!PAPER] · §2
>
> **What it says:** "when tasks are not fully independent, the lack of a shared global context leaves their results disconnected. Several sessions replying to the user separately also make the interaction confusing."
>
> **What it means:**
>
> Design two: each message gets a new session. Now everything runs at once. But Alice's report and Bob's null pointer land in two sessions. Two agents hunt one bug, and two voices answer in the chat.

{{FIG:rk2_three|One pile, loose sheets, or a desk with rooms behind it. Only the third keeps one memory and still works side by side.}}

One design gives **continuity**: somebody knows everything. The other gives **throughput**: much gets done in an hour. The essay wants both, and takes each one from a different layer.

## Two levels {§2}

> [!PAPER] · §2 · Figure 4
> [![The Router layer in front of three Worker Sessions](/img/papers/deepseek-superagent/fig04-two-level.png)](/img/papers/deepseek-superagent/fig04-two-level.png)
>
> **What it says:** "Two-level architecture: the Router layer handles all routing and external interaction, while multiple isolated Worker Sessions execute tasks concurrently"
>
> **What it means:**
>
> Left of the blue box are people and their channels. Right of it are the sessions that work. Each answer to a person comes out of the box. So people always meet the same one, and the Workers never talk to people. (Later messages may take a short way in. Part 3 shows it.)

> [!DEFINITION] Router
> The layer that talks to people, remembers what belongs together, and hands out tasks. It does not do the tasks.

> [!DEFINITION] Worker
> A session that works on one task. It has its own clean history and all the tools it needs.

{{FIG:morning|The busy morning of Part 1, cut into two levels. Each task has a Worker. Lunch and praise are stopped before the Router. Part 3 shows how.}}

The essay adds a thought that reaches beyond the drawing. It says that managing sessions by hand is mostly a habit, left over from the first programs around language models. For the user, a session should be like a page in the memory of your computer: it is there, and you never think of it.

## The Router keeps its hands free {§2.1}

> [!PAPER] · §2.1
>
> **What it says:** "To keep this single global node from becoming a performance bottleneck, the Router layer is designed not to execute tasks itself. It only interacts with humans and dispatches tasks, and it can run without a Bash tool at all."
>
> **What it means:**
>
> Bash is the tool that runs commands on a machine. Without it, the Router has no easy way to start the work itself. This is stronger than asking it politely. In [Part 7](part-7-the-team-chat-test.md), we will see a model that was asked politely and did the work itself anyway.

The open prototype is less strict here. Its main session does have a `bash` tool. After five seconds, a command moves to the background. Mostly, only the prompt tells it to leave the code to the Workers.

Is this not simply a team of agents with a leader? The difference is small to draw and large to run:

| | A team with a leader | Router and Workers |
|---|---|---|
| What comes in | one large task | many separate tasks |
| What the centre does | cuts the task into steps, plans, checks | passes each task on, and remembers how they relate |
| How the members depend on each other | tightly | hardly at all |
| What the centre must know | the whole problem in depth | who works on what |

> [!PAPER] · §2.1
>
> **What it says:** "In our experience, the Router layer's work is often simpler than expected, and a lighter model can usually provide both speed and quality."
>
> **What it means:**
>
> "Is this a new task, or does it belong to the blank page?" is an easier question than "why is this page blank?". So a small, quick model may sit at the desk, while the strongest model sits in the rooms. The essay gives no measurement for this, and it does not name the models.

Can one Router keep up when many messages come at once? That is a good worry, and it has [a page of its own](part-8-can-one-router-keep-up.md).

If one Router is ever too slow, it can be split into several. But then each part knows only its own share of the story. That is the first problem again, one floor higher.

## The Workers stay in their rooms {§2.2}

> [!PAPER] · §2.2
>
> **What it says:** "Workers never interact with humans directly. Their reasoning process and tool calls stay out of external channels. Instead, each Worker reports its status to the Router layer, which handles all replies to the user."
>
> **What it means:**
>
> A Worker that searches for a bug writes hundreds of lines: files, guesses, failed tries. None of that belongs in a chat with twenty people. It goes into the Worker's own history. The Router gets a short report and tells the chat one sentence.

{{FIG:rk2_rooms|The noise of the work stays behind the door. One short report comes out.}}

What if two Workers change the same file? The essay does not let them chat with each other. Both can follow the same conversation, for example the same pull request. Then both hear the same news, and each may notice the clash. [Part 3](part-3-which-messages-matter.md) shows how this following works. Only the rare rest goes through the Router.

And a Worker may be large inside. It can start helpers of its own, and the Router does not need to know.

## Let us run the morning {§2}

How much does the cut change? We wrote a small simulation. The counts follow the essay's test: 300 messages, and 20 of them ask for work. The one hour is our choice. We left out both filters, so even small talk reaches the Router. Later messages about a task go straight to its Worker.

Each task needs 2 to 4 minutes. A model call and the work are both only timers.

We compare the first and the third design. The first is a single session that reads each message and does each task. It works in pieces of at most one minute. Between two pieces, it reads what has come in. The third is a Router with one Worker for each task.

[![Terminal: one session against Router and Workers on a simulated morning](/img/papers/deepseek-superagent/sa_part2_morning-run.png)](/img/papers/deepseek-superagent/sa_part2_morning-run.png)

"p50" is the middle value: half of the tasks were faster. "p95" is the time by which about 95 of 100 tasks were done.

{{FIG:minutes|Our simulation, 100 tasks from 5 runs, sorted from the fastest to the slowest. With Router and Workers, nearly all tasks take as long as their own work. In one session, they stand in line.}}

One session needs 20.2 minutes for the middle task, and Router and Workers need 3.5. Why so much? The 20 tasks arrive within 44 minutes and need 3.16 minutes each on average. That is 63 minutes of work for 44 minutes of morning. One pair of hands cannot do it. A line must grow.

{{SCENE:pp_sa_morning|The same 20 tasks in two designs, with even times. Choose the second design and look at the line: it never forms.}}

The price stands in the last column of the first table: 367 model calls in place of 184. The reason is not the second level itself. In one session, messages pile up during the work, and one call then reads many of them. Free sessions read each message sooner, in smaller groups. That is faster and costs more calls.

### How many Workers?

There is a simple rule for a first guess. If $$\lambda$$ tasks arrive each minute and each one needs $$S$$ minutes of work, then this many Workers' worth of work comes in:

$$
L = \lambda \, S
$$

**By hand.** $$\lambda = 20 / 44 \approx 0.45$$ tasks per minute, and $$S = 3.16$$ minutes. So $$L = 0.45 \times 3.16 \approx 1.4$$. One Worker is too few: work comes in faster than it gets done. Two are enough on average, but tasks come in clumps, so some will still wait.

This counts only the coding. A Worker also spends time on model calls and on reading messages. Little's law, a famous rule about waiting lines, has the same form. But it takes the **full** time that a task holds a Worker. If things run evenly for a long time, it gives the average number of busy Workers.

{{FIG:caps|Our simulation with a limit on the tasks in work at once. Two are almost enough for the middle task. The slowest tasks still gain from a third and a fourth.}}

So here, three places nearly keep the middle task as fast as no limit. Four nearly keep the p95 too: 4.4 minutes and not 4.3.

Our limit counts tasks. A Worker that has reported and only reads a late message needs no place. The open prototype counts differently: each Worker that is running takes a place. It has three places unless you change the setting, plus one extra for a person's message to a task that exists.

> [!WARNING] What this simulation does not show
> It is our own small model. We chose the times. Nothing here says that the results of a Worker are correct, or that real tasks are independent. DeepSeek's own test uses a real model and a tool for helpers, and comes in Part 7. Its times cannot be compared with ours.

> [!TIP] Try it yourself
> A team sends 30 tasks in an hour, and each needs 6 minutes of work. For how many Workers is this enough work? Would you plan with exactly three?

<details><summary>The answer</summary>

$$\lambda = 30 / 60 = 0.5$$ tasks per minute, so $$L = 0.5 \times 6 = 3$$ Workers. Three have exactly enough time, if the tasks come perfectly evenly. There is nothing left for a clump of tasks or a long one. So plan with more than three, and measure.

</details>

> [!WARNING] A common mistake
> "The Router is the clever boss who plans everything." It is closer to the front desk. It does not cut a task into steps and does not judge the code. If the Router begins to think about the bug, everybody behind Alice waits.

> [!TAKEAWAYS]
> - One session for everything knows all and does one thing at a time. One session for each message works side by side, but none knows what the others know.
> - The Router tracks which tasks belong together, looks up old details when it needs them, and talks to people. Each Worker does one task with a clean history.
> - The Router can do without the tools for the work itself.
> - In our simulation the middle task took 3.5 minutes in place of 20.2, for twice as many model calls.
> - Arrivals per minute × minutes of work = how many Workers' worth of work comes in. Plan with more.

## Check yourself

<details><summary>Why might you give the Router no tool for running commands?</summary>

Then it cannot start long work itself. In a normal loop, it could not answer anybody until that work ends. The open prototype keeps the tool, but moves long commands to the background.

</details>

<details><summary>What is the difference between a team leader and a Router?</summary>

The leader cuts one large task into steps and must understand it. The Router hands out separate tasks and only tracks how they relate.

</details>

<details><summary>Bob writes a second message about the blank page. What happens to it in each of the three designs?</summary>

One session: it joins the long pile. One session for each message: a new session starts and does not know Alice's report. Two levels: it reaches the Worker that hunts this bug, if that Worker follows the conversation.

</details>

But which of 300 messages should reach anybody at all? [Part 3](part-3-which-messages-matter.md) sorts the mail.

## The page on one map

{{MAP:part-2-router-and-workers}}

## The essay and the code

[The essay, §2](https://x.com/DeepSeekHarness/status/2116857257245987236) · [the open prototype](https://github.com/deepseek-ai/dsh-superagent-prototype) · [sa_part2_morning.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/deepseek-superagent/sa_part2_morning.py)
