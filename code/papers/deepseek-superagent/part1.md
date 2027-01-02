---
title: "The Ceiling Is Your Attention"
description: "Why five agents can be too many for one person, what DeepSeek's Super-agent promises instead, and the whole design in one picture."
part: 1
covers: "§1, Figures 1, 2 and 3"
date: 2027-01-02
tags: [agents, multi-agent, proactive-agents, human-attention, llm]
---

It is ten past nine. Alice has five agents at work, each in its own window. One adds the font settings. One hunts a bug. One waits for her answer, and has waited for six minutes, because she was reading the fourth window.

No agent is slow here. Alice is the one who is busy. This page is about that limit, and about the picture that DeepSeek draws to get past it.

## A busy morning

We will follow one morning through the whole series. We put it together from the examples in the essay's own figures. Alice, Bob and their team share one group chat and one code repository. Here is what arrives:

- User B would like separate fonts for text, code and the terminal. A maintainer asks the agent to add this.
- In another group, which the agent does not watch, someone asks where to eat lunch.
- User A complains: a click on a session in an unfocused window starts a rename. Nobody asks the agent.
- Alice writes that the page sometimes goes blank. Bob sees the same, with a null pointer error. Alice asks the agent to find it and fix it.
- A **pull request** opens with that fix: a proposed change that others review. Tests run automatically after each change, as part of what is called **CI**. One of them fails. A reviewer wants one more test.
- Someone says that the new version looks clean.
- On GitHub, a maintainer and a designer do not like the first layout of the font settings.

So we have three real jobs, many small messages about them, and some chatter. Who keeps all this apart?

## The person in the middle {§1}

> [!PAPER] · §1
>
> **What it says:** "In our experience, a person can usually follow only 3 to 5 active sessions at once. With these designs, a single task is limited by model capability, but multi-tasking is limited by human attention."
>
> **What it means:**
>
> Each session knows only its own history. So you become the memory between them. You know that window 3 has seen the bug report and window 4 has not. You carry messages from one to the other, and you answer every question.
>
> "In our experience" is an honest phrase. The 3 to 5 is what the team noticed. The essay gives no data for it.

{{FIG:rk1_switch|Five agents, one person. Every line goes through Alice, so she is the narrow place.}}

### Why there must be a ceiling

We can see with a little arithmetic that some ceiling must exist. Suppose that a session works alone for $$w$$ minutes. Then it needs you for $$h$$ minutes: you read, you decide, you answer. Then it goes on.

There are two limits on how many tasks per minute $$N$$ sessions can finish. First, one session needs at least $$w + h$$ minutes for each round, so $$N$$ sessions finish at most $$N / (w + h)$$. Second, each round takes $$h$$ minutes of your time, and you have only one head. So nobody can finish more than $$1 / h$$. The smaller limit counts:

$$
X(N) \le \min \left( \frac{N}{w + h}, \; \frac{1}{h} \right)
$$

The two limits meet where $$N / (w + h) = 1 / h$$. That point is called the knee. From there on, **you** are the tighter limit:

$$
N^{*} = \frac{w + h}{h}
$$

| Symbol | Meaning |
|---|---|
| $$N$$ | how many sessions you keep open |
| $$w$$ | minutes that a session works alone |
| $$h$$ | minutes of you that it then needs |
| $$X(N)$$ | finished rounds per minute |
| $$N^{*}$$ | the knee: with more sessions than this, you are the limit |

**By hand.** An agent works alone for 8 minutes and then needs you for 2. The knee is $$(8 + 2) / 2 = 5$$ sessions, and in the long run you cannot finish more than $$60 / 2 = 30$$ rounds an hour. If it needs you for 4 minutes, the knee is $$(8 + 4) / 4 = 3$$.

{{SCENE:pp_sa_knee|Sessions around one person, with 8 minutes alone and 2 minutes of you in each round. All times are equal here. Choose 3, 5 or 12 sessions and watch the line in the middle.}}

This is an old rule from the study of waiting lines. Real times are not all equal, so sessions sometimes need you at the same moment. We let a small simulation play 200 hours with random times:

[![Terminal: tasks per hour for 1 to 12 sessions](/img/papers/deepseek-superagent/sa_part1_attention-run.png)](/img/papers/deepseek-superagent/sa_part1_attention-run.png)

{{FIG:knee|Our simulation. The curve bends around the knee. After that, a further session adds little, and the line in front of the person grows.}}

Look at the last column of the first table, with 2 minutes of you. With 5 sessions, a session that needs you waits 2.5 minutes on average. With 12 sessions, the average is 14 minutes. But the number of finished tasks rises only from 24.0 to 30.0 an hour.

> [!WARNING] What this simulation does not show
> We chose 8, 2 and 4 minutes so that the knee falls near the essay's range. The result says nothing about real people. It also leaves out the worst part, which has no number here: the effort of switching, and of remembering who knows what.

The formula also shows the way out. Your own minutes $$h$$ stand below the line. If each task needs less of **you**, the ceiling rises.

## Why one connected session is not enough {§1}

Could we simply connect the group chat to one normal agent, which runs on your laptop and does one thing at a time?

> [!PAPER] · §1
>
> **What it says:** "It still runs in one synchronous session that blocks on long operations, contexts from different tasks get mixed together, and everything stops whenever the local device goes offline."
>
> **What it means:**
>
> Three walls stand in one sentence. The agent **blocks**: while it runs ten minutes of tests, nobody gets an answer. Its memory **mixes**: the font task and the error report lie in one pile. And it **stops**: when the laptop sleeps, the whole team loses its agent.

{{FIG:rk1_walls|Three walls that a single session runs into, and the parts of this series that take each one down.}}

So the essay gives up the idea that a session **is** the agent.

> [!DEFINITION] Super-agent
> DeepSeek's name for one always-on agent and the system around it. To people it looks like a single colleague in the chat and on GitHub. Inside, it works on many tasks at once.

## Two true stories

The essay shows two scenes from DeepSeek's own team. They say best what the authors want.

> [!PAPER] · §1 · Figure 1
> [![One font task moves between the group chat and GitHub](/img/papers/deepseek-superagent/fig01-cross-channel.png)](/img/papers/deepseek-superagent/fig01-cross-channel.png)
>
> **What it says:** "The same task continues across an IM group chat and a GitHub Pull Request review"
>
> **What it means:**
>
> IM means instant messaging, the group chat. Follow the tags on the left. The wish for fonts starts in the chat. The discussion about the layout happens on GitHub, where two people change the plan twice. The last message, "merged", goes back to the chat where it all began.
>
> Nobody had to tell the agent that these belong together. With one session for each window, somebody would have had to.

> [!PAPER] · §1 · Figure 2
> [![A bug is fixed although nobody asked](/img/papers/deepseek-superagent/fig02-proactive-fix.png)](/img/papers/deepseek-superagent/fig02-proactive-fix.png)
>
> **What it says:** "The agent monitors a public group chat and, without being @-mentioned, finds a bug and opens a Pull Request to fix it"
>
> **What it means:**
>
> User A only complained. The agent heard it, tried it out quietly, and found the cause. The first click wakes the window, and the next one is counted as a double-click. Then it came back with a finished fix.
>
> After the complaint, nobody had to give an order or answer a question before the fix was there. In the words of our formula, this is the hope for a smaller $$h$$.

## Four promises {§1}

> [!PAPER] · §1
>
> **What it says:** "No single ReAct loop can provide all four characteristics at once, so they have to come from the system architecture around it."
>
> **What it means:**
>
> The four are: **continuous**, it always feels like one agent. **Productive**, it answers quickly and does several jobs at once. **Proactive**, it acts on what matters and is otherwise quiet. **Persistent**, it is always online and repairs itself.
>
> The sentence above is the main claim of the essay. A better model can need less help and decide better. But one loop still does one step at a time. So the loop needs a good building around it.

{{FIG:promises|Each promise, where we see it in the busy morning, and the parts of the design that keep it.}}

The table of parts follows the essay's own list. Two levels help with two promises: one conversation, and several jobs at once. Full-duplex also helps with two. The word means that you can give new instructions while earlier work goes on. Many channels means that you can change from chat to GitHub without losing the thread. Part 5 shows both.

## The whole design in one picture {§Figure 3}

> [!PAPER] · §1 · Figure 3
> [![The overall architecture of a Super-agent](/img/papers/deepseek-superagent/fig03-architecture.png)](/img/papers/deepseek-superagent/fig03-architecture.png)
>
> **What it says:** "Overall architecture of a Super-agent, with labels [2] through [6] corresponding to Sections 2 through 6"
>
> **What it means:**
>
> Follow Alice's message about the blank page, from the top left. It arrives as an event, a **Trigger**. A **filter** lets it pass. The **Router** reads it, answers Alice, and gives the job to a **Worker**. The Worker uses a real machine, its **environment**, to search for the bug.
>
> The Worker opens a pull request and follows it. Later a test fails there. That event takes the blue dashed line: it goes straight to the Worker that already knows the story. Everybody's history lies in the **database** below. And a **Watchdog** looks at all this from outside.

If you remember one sentence of this page, take this one: **people talk to one agent, and the sessions are hidden inside.** The next pages open the boxes one by one.

> [!TIP] Try it yourself
> Your agents work alone for 27 minutes and then need you for 3. Where is the knee? What happens to it if you write better instructions, so that they need you for only 1.5 minutes after the same 27?

<details><summary>The answer</summary>

$$(27 + 3) / 3 = 10$$ sessions. With 1.5 minutes: $$(27 + 1.5) / 1.5 = 19$$. Half of your minutes in each round, almost twice the sessions.

</details>

> [!WARNING] A common mistake
> "A Super-agent is a smarter model." The model can be the same. What changes is who remembers, who sorts the messages, and who waits.

> [!TAKEAWAYS]
> - DeepSeek's team says that a person can follow 3 to 5 active sessions. This is experience, and the essay shows no data for it.
> - If a session works alone for w minutes and then needs you for h, you are the limit from (w + h) / h sessions on. Further sessions then add little.
> - One simple session on a laptop, connected to a chat, blocks, mixes its tasks, and stops with the laptop.
> - A Super-agent should be continuous, productive, proactive and persistent. One loop cannot be all four.
> - People talk to one agent. Its sessions are an inner detail.

## Check yourself

<details><summary>Why do 12 sessions finish hardly more than 8 in our simulation?</summary>

The person is already busy almost all the time. More sessions only wait longer.

</details>

<details><summary>Which of the three walls does a faster laptop take down?</summary>

None of them. The loop still waits for its tools, tasks still mix in one history, and a closed laptop is still closed.

</details>

<details><summary>In Figure 1, what would go wrong with one session for each channel?</summary>

The GitHub session would not know about the request in the chat, and the chat would not hear that the change was merged.

</details>

One agent outside, many sessions inside: how should we cut it? [Part 2](part-2-router-and-workers.md) compares three ways.

## The page on one map

{{MAP:part-1-the-attention-ceiling}}

## The essay and the code

[The essay](https://x.com/DeepSeekHarness/status/2116857257245987236) · [the open prototype](https://github.com/deepseek-ai/dsh-superagent-prototype) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-superagent)
