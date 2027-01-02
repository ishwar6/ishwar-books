---
title: "The Whole Paper on One Page: One Agent for a Whole Team"
label: Summary
order: -1
description: "DeepSeek's Super-agent essay from start to end in one lesson: why people become the limit, how one Router and many Workers help, and what the tests show."
covers: "The whole essay, in short"
date: 2027-01-02
tags: [deepseek, agents, multi-agent, proactive-agents, orchestration, llm]
---

## The essay in five sentences

1. Agents need less and less help with one task, so the new limit is the person who must watch many of them.
2. DeepSeek's Harness team describes a **Super-agent**: one agent for people to talk to, with many hidden sessions behind it.
3. A Router talks and hands out work, Workers do the work side by side, and events wake the agent, so nobody has to.
4. Its memory lies in a database, its hands are on the machines where the work is, and a separate guard watches over it all.
5. In a small test with simulated work, it finished tasks sooner and more evenly than one session, but it read far more text again.

This page explains each of these sentences. The text is an essay on the web, and it describes ideas, not the features of a product.

## The problem: five agents and one busy person {§1}

An **agent** is a language model in a loop. The model decides on a step, and a **tool**, a program such as a test, carries it out. Then the model looks at the result. Each request to the model is a **call**. One such running conversation, with its whole history, is a **session**. Its length is counted in **tokens**, small pieces of text.

It is ten past nine. Alice has five sessions open, each in its own window. One adds new font settings. One looks for the reason why a page sometimes goes blank. One has waited for her answer for six minutes, because she was reading the fourth window.

No agent is slow here. Alice is. Each session knows only its own history, so she must remember who knows what, and carry messages between them. The team writes that "a person can usually follow only 3 to 5 active sessions at once". This is its experience. The essay shows no data for it.

A little arithmetic shows why such a limit must exist. A session works alone for $$w$$ minutes, and then it needs $$h$$ minutes of you. So $$N$$ sessions finish at most $$N / (w + h)$$ rounds a minute, and you can handle at most $$1 / h$$. The two limits meet at

$$
N^{*} = \frac{w + h}{h}
$$

With 8 minutes alone and 2 minutes of you, that is $$(8 + 2) / 2 = 5$$ sessions.

Beyond it, you are the tighter limit. In our simulation with uneven times, 8 sessions finished 29.1 tasks an hour and 5 finished 24.0. But the wait grew from 2.5 to 6.5 minutes.

Now look at $$h$$ below the line: if each task needs less of **you**, the limit rises. That is the aim of the whole design. [Part 1](part-1-the-attention-ceiling.md) derives the rule and tests it.

Could we connect the team chat to one normal agent on a laptop? It would run into three walls:

- It **blocks**. During a long test, nobody gets an answer.
- It **mixes**. All tasks lie in one history.
- It **stops**. When the laptop sleeps, the agent sleeps.

The next five ideas take these walls down. We follow Alice's blank page through all of them.

## Idea 1: one Router, many Workers {§2}

**The problem.** Put all messages into one session, and it knows everything but does one thing at a time. Give each message its own session, and all work runs at once. But then Alice and Bob report the same blank page, two agents hunt one bug, and two voices answer.

**The idea.** Cut the agent into two levels, like a hotel with a front desk.

- The **Router** is the desk. It talks to people, remembers which tasks belong together, and hands out work. It does not do the work.
- Each **Worker** is a session with one task, its own clean history and all the tools. It never talks to people. It reports to the Router.

{{FIG:rk2_three|One pile, loose sheets, or a desk with rooms behind it. Only the third keeps one memory and still works side by side.}}

How many Workers does a morning need? If $$\lambda$$ tasks arrive each minute, and each needs $$S$$ minutes of work, then this much work comes in:

$$
L = \lambda\, S
$$

In our simulated morning, 20 tasks arrive in 44 minutes, and each needs 3.16 minutes on average. So $$L = 20 / 44 \times 3.16 \approx 1.4$$. One pair of hands is too few, and a line must grow. Two are enough on average, and a few more help when tasks come in clumps.

{{SCENE:pp_sa_morning|A simpler version of the morning: even times, and no time for the model calls. Choose the second design and look at the line: it never forms.}}

**What it changed.** We simulated five mornings of 20 tasks. The middle task took 20.2 minutes in one session, 4.2 with two Workers, and 3.5 with as many Workers as tasks. The last design needed twice as many model calls: 367 in place of 184. Free sessions read each message sooner, in smaller groups.

No real model took part, so this shows the waiting lines and nothing else. [Part 2](part-2-router-and-workers.md) has the details.

**Is the Router now the narrow place?** Say that one call takes 2.5 seconds and handles one message. Then it can serve $$60 / 2.5 = 24$$ messages a minute, and at 40 the line grows without end.

But the Router does not have to take them one by one. Everything that arrived during one call goes together into the next. A model reads many messages at once, side by side, so a larger group takes only a little longer.

DeepSeek tested its Router alone (§7.2). The load rose from about 1 to about 40 messages a minute that needed a decision. The groups grew from 1.0 to 2.8 messages, and one call from 2.5 to 3.9 seconds.

One decision can need several calls, for example to look something up first. The model time for each decision, shared out over the group, fell from 6.4 to 1.6 seconds. How long a message waited is not reported.

So the team sees no need for a second Router at its present size. It does not say where the limit is. [Part 8](part-8-can-one-router-keep-up.md) builds a small model of this.

## Idea 2: events wake the agent, and most are ignored {§3.1, §3.2}

**The problem.** A normal agent sleeps until somebody types. This one should notice Alice's words "the page sometimes goes blank", although she asked nobody. So it must listen to chats, reviews and test results. But most messages there need no action. A large model that thinks about each one is slow and costly.

**The idea.** Use two gates, the cheap one first. Gate one is plain code. It looks only at the envelope: which group, which sender? Gate two is a model. It reads the message and decides if there is something to do.

With $$N$$ messages, of which the share $$p$$ passes the first gate, the cost is

$$
C = N\, c_{\text{code}} + p\, N\, c_{\text{model}}
$$

Here $$c_{\text{code}}$$ and $$c_{\text{model}}$$ are the times for one check. Code takes almost no time, so about the share $$p$$ of the model's work is left. In our test with 40 messages, 18 passed: $$p = 18 / 40 = 0.45$$. So 18 model calls are enough, not 40. (To compare, we let the model judge all 40.)

The first gate did more than save time. The small model alone raised four false alarms, such as "My printer is broken again". Code stopped them all: two came from the lunch group, and two from an advertising bot. The text alone does not tell this. But 40 messages that we wrote ourselves prove little.

**And who gets the message?** Alice's report is new, so the Router reads it and gives it to a Worker. The Worker opens a pull request, a proposed change that others review. Later a test fails there. Must the Router read this too?

No. Events that belong together by their place form a **Thread**: one chat topic, or one pull request. The Worker **subscribes** to the Threads of its task. From then on, code delivers each new event straight to it. The essay calls this **pass-through**. The Router can still see the event, but it has nothing to decide.

{{FIG:rk3_mail|The first letter goes to the front desk. Later letters of a Thread that the Worker follows go straight to the room.}}

**What it changed.** In DeepSeek's test, the Router made about 30% more decisions without pass-through, and all sessions together read about 37% more stored tokens. The times were nearly the same. So in this test, the short path saved reading, not time. [Part 3](part-3-which-messages-matter.md) sorts the mail of a whole morning.

## Idea 3: the window is a small desk {§3.3}

**The problem.** A model can only use what lies in its **context window**, the text of the current call. If you put in too much, the important line is hidden, and every step reads it all again. If you put in too little, the model must fetch things one by one.

**The idea.** Treat the window like a **cache**, a small and quick store in front of a large one. Two moves are enough:

- **Inline:** put in what will probably be needed soon. That is what stands near the message, in time or in place.
- **Spill:** keep the rest outside, and leave a short summary or a pointer.

How much room does this take? The open prototype of the essay has fixed limits for one of its views. The message itself may have 4,000 characters, and up to 4 near neighbours 1,200 each. Up to 11 further messages get 400 each, and all others 50. For a Thread of $$n$$ loaded messages, with $$n$$ at least 16, the view keeps at most

$$
4{,}000 + 4 \times 1{,}200 + 11 \times 400 + 50\,(n - 16)
$$

characters of them. For $$n = 100$$ that is $$13{,}200 + 4{,}200 = 17{,}400$$, however long the messages are. Names, numbers and other new messages come on top.

**What it changed.** It also gives a way back to old stories. In the evening somebody asks: "What happened with that blank page?" The Router no longer has the details. But each message, Thread and Worker has a number, and each one names its relatives.

So if it has found Alice's message, it can walk: from there to the Thread, to the Worker, to the pull request. The essay calls this **Chain of Recall**. We walked through a toy store by hand, without a model, from a message in which Alice asks for the repair. Four small reads brought in 461 tokens. Everything at once would be 9,657.

The walk has its price: more steps, and if the only link to a card is missing, it stops. The essay reports no test of how often it succeeds. [Part 4](part-4-what-goes-into-the-window.md) walks it card by card.

## Idea 4: start early, and never block {§3.4, §4}

**The problem.** People wait twice. They wait for the work, which begins only when somebody asks. And they wait for an answer, when the agent is busy with a long test.

**The idea for the first wait.** Begin before anybody asks. When the agent hears of the blank page, it tries to repeat the error and repair it, quietly. If nobody wants the fix, it is thrown away. Computer chips do the same and call it **speculative execution**.

A guess costs machine work. If a fix takes $$W$$ minutes and people want the share $$p$$ of all fixes, each wanted one costs

$$
\frac{W}{p}
$$

minutes of work. For $$W = 20$$ and $$p = 0.5$$, that is 40.

So the team set a strict rule for speaking. The agent must have seen the error itself, and the repair must be simple. Otherwise it stays quiet. A private wrong guess costs only machine time, and a published one also costs attention.

**The idea for the second wait.** Do not stand in front of the oven. In a simple loop, the call `run()` holds the agent until the tool is done. With `start()`, it gets "Started" at once and can read the next message. The result arrives later, as one more message.

The essay calls such a conversation **full-duplex**: both sides can speak at any time.

{{FIG:rk5_oven|On the left, the cook watches the oven until it rings. On the right, the cook sets a timer and talks to the guests.}}

**What it changed.** We ran both loops with timers: 0.3 seconds for a model call and 6 for the tool. So the tool was done after 6.3 seconds. A second message came after 2 seconds.

In the first loop it waited 4.3 seconds for the tool and then for two calls: $$4.3 + 0.3 + 0.3 = 4.9$$ seconds. In the second it waited 0.3. The tool itself was not faster.

Answers should also fit the room. A chat gets one short result, and the pull request gets the full story. For the chat, the team found a hard limit of 100 words for each reply effective. Code can check it. [Part 5](part-5-act-early-and-keep-talking.md) has both experiments.

## Idea 5: never offline {§5, §6}

**The problem.** At six, Alice closes her laptop. In a normal agent, three things are tied to this one machine. They are the loop that thinks, the history of the session, and the **environment**: the code, the tools and the keys.

**The idea.** Cut twice.

1. **The loop and the history.** The loop runs in the cloud and keeps nothing that would be missed. The history lies in a database. If the loop dies, a new one reads the history and goes on.
2. **The loop and the environment.** The environment stays where it is, because a real one is full of small things that are hard to copy. A small helper program on each machine, a **daemon**, carries out commands and sends back the results.

{{FIG:rk6_house|The thinking is in the cloud, the hands are where the work is. When the laptop sleeps, only its own jobs wait.}}

We tried the first cut with a small program of ten steps, and killed it after step 6. With a database, the next one went on at step 7. Without, it began again at step 1.

**A guard outside.** Not every trouble is a crash. A Worker can try the same wrong repair again and again. Ask it "are you alive?", and the answer is yes. So the **Watchdog**, a separate agent outside the system, also asks: "What is new since my last visit?"

Say that it comes every $$V$$ minutes, and that trouble is equally likely to begin at each moment between two visits. Then it stays hidden on average for

$$
\text{a crash: } \frac{V}{2} \qquad\qquad \text{a loop: } \frac{V}{2} + V = \frac{3V}{2}
$$

A loop takes longer, because in our model the guard must look twice to see that nothing has changed. With a visit every 20 minutes, a crash costs 10 minutes and a loop 30. The essay gives no such numbers and no test of its Watchdog. [Part 6](part-6-never-offline.md) kills the process and sets up the guard.

## How it all fits together {§1, Figure 3}

Follow the blank page once more, now through the whole system.

{{FIG:rks_whole|The whole system. People meet only the Router. Thick line: later events go straight to the Worker that already knows the story.}}

1. **It arrives.** Alice writes in the chat. Code sees that the group is on its list, and a model sees that this may be work.
2. **It is handed out.** Nobody asked for help, so the Router says nothing yet. It opens a Worker, and the Worker follows the Thread.
3. **It is done.** The Worker repeats the error on a real machine and opens a pull request. A test fails there, the event goes straight back to it, and it corrects the fix. Meanwhile, another Worker builds the font settings.
4. **It is told.** The Worker reports to the Router, and the Router tells the chat: the cause is found, please review the fix.

All the time, each history is written to the database, and the Watchdog looks in from outside.

See how the ideas need each other. The Router can stay one single memory because it does no work, reads in groups, and need not hand out the later events. It may forget details because it can walk back to them. And the agent can act without being asked only because it knows when to be silent.

The essay says openly that these ideas are not new. Two paths, caches, early guesses and watchdogs come from chips, databases and operating systems. What is new is the place where they are used. DeepSeek says that its own Super-agent already runs continuously.

## The results that matter {§7}

DeepSeek sent the same stream to four designs, five times each. Each run had about 300 messages, and about 20 of them asked for work. The model and its decisions were real. The coding was not: a tool only let time pass. Messages and work were squeezed to a quarter of their time, and the model calls were not. So these are not office minutes.

Both single sessions could start helpers, called **subagents**. They differed only in the prompt, the written instruction to the model.

{{FIG:chart|DeepSeek's results in minutes. The upper bar of each pair is the middle task, the lower one the p95.}}

| Design | Middle task (p50) | p95 | Stored tokens read, per run |
|---|---|---|---|
| **Super-agent** | 12.4 min | 15.7 min | 23.2 million |
| Super-agent without pass-through | 12.6 min | 15.5 min | 31.8 million |
| One session, may use subagents "when appropriate" | 20.4 min | 29.5 min | 6.1 million |
| One session, told to "prefer handing" it on, and "do only small things yourself" | 13.8 min | 29.0 min | 10.8 million |

The **p95** is the time that about 95 of 100 tasks do not exceed. Stored tokens are a repeated beginning of the text, whose calculation the server has kept in a cache. (This is not the window of Idea 3.) They are counted again in each call. The essay does not list the other tokens.

How should you read this?

- **The middle is a little better, the tail much better.** Against the last design, the middle task needs 10% less time. The p95 is 15.7 in place of 29.0 minutes.
- **The tail comes from one run.** With the neutral prompt, the model never used a helper. In four of five runs, the last design did. In one run, the model found the work "small" and did it alone. In our simulation of this, one slow run of five holds 20% of the tasks, and so it fills the slowest 5%. The essay does not say how it joined its runs.
- **So the lesson is about who decides.** A prompt leaves the choice to the model each time. Two levels make the choice once, for every task.
- **It is not free.** The Super-agent read almost four times as many stored tokens as the first single session.
- **Small differences are open.** The essay gives no spread between the runs. So nobody can say if 12.4 against 12.6 is chance.

[Part 7](part-7-the-team-chat-test.md) rebuilds the tail in a simulation.

## Limits, and what the essay does not show {§7, §8}

- **Nothing is known about the quality of the work.** The coding was only a clock. The authors call their results "indicative only".
- **The test is small and their own.** The messages were made up.
- **Several ideas were not measured:** the two gates, Chain of Recall, early starts, the cloud design and the Watchdog.

The authors also name four open problems:

1. **Growth.** After months of work, long-term memory becomes the main limit. It is also open when one Router should become several.
2. **People in the middle.** If sessions are hidden, what should a person see, and how can they step in halfway?
3. **Walls.** One Super-agent has one shared memory. Groups with secrets need their own, and then these agents must learn to talk safely.
4. **Safety.** One loop commands many machines. A **prompt injection**, an order hidden in a message or a file, could reach them all. Keys can leak even without an attack, when they get into the history. So the agent should use keys that it never sees.

Until the last point is solved, the essay says, such an agent "can only work within a very small, trusted scope". [Part 9](part-9-open-problems-and-the-agents-you-know.md) builds a toy guard for keys. It also compares three products, which we leave out here.

The open prototype is smaller than the essay. It has the two levels, the gates and pass-through. It runs on one machine, and it has no Watchdog that judges progress.

> [!TAKEAWAYS]
> - When agents get better, human attention becomes the limit. Count the minutes that a task needs from you.
> - Separate talking from working. One memory at the desk, many hands in the rooms.
> - Ask the cheap question first. Code can say who wrote, and only then must a model say what it means.
> - A window is a desk, not an archive. Put near things in, and leave a pointer to the rest.
> - Start long work, do not wait for it. And start early only if a wrong guess stays private.
> - Keep nothing important in the part that can die. Let a guard outside ask for progress, not only for a heartbeat.
> - A prompt asks a model to behave. A structure decides it for every task.

## Check yourself

<details><summary>Your agents work alone for 12 minutes and then need you for 3. At how many sessions do the two limits meet? What if they need you for only 1 minute?</summary>

$$(12 + 3) / 3 = 5$$. With 1 minute: $$(12 + 1) / 1 = 13$$.

</details>

<details><summary>Why may the Router not repair the bug itself, if it is only a small one?</summary>

Each repair takes its model calls away from the desk, and its one memory fills with details of a single task. And "small" is a judgment that can be wrong, as in the one slow run of the test.

</details>

<details><summary>A test fails in a pull request that a Worker already follows. Who must decide where it goes?</summary>

Nobody. Code looks up who follows this Thread and delivers the event to the Worker. The Router can still see it.

</details>

<details><summary>A chat has 500 messages a day, and code lets 20% pass. How many model calls does the second gate need?</summary>

$$0.2 \times 500 = 100$$ calls, if each message is judged alone.

</details>

<details><summary>Why does a check every minute for "are you alive?" never find a Worker that goes in circles?</summary>

Because it is alive. Only a question about progress can find it.

</details>

## Where to go next

| Your question | Read |
|---|---|
| What are sessions, windows and loops? | [Background](background-from-a-chat-window-to-an-always-on-agent.md) |
| Why is the person the limit, and how is the agent cut? | [Parts 1](part-1-the-attention-ceiling.md) and [2](part-2-router-and-workers.md) |
| How does a message become an action? | [Parts 3](part-3-which-messages-matter.md), [4](part-4-what-goes-into-the-window.md) and [5](part-5-act-early-and-keep-talking.md) |
| How does it stay online? | [Part 6](part-6-never-offline.md) |
| Can I trust the test, and can one Router keep up? | [Parts 7](part-7-the-team-chat-test.md) and [8](part-8-can-one-router-keep-up.md) |
| What is unsolved? | [Part 9](part-9-open-problems-and-the-agents-you-know.md) |

## The essay and the code

[The essay in English](https://x.com/DeepSeekHarness/status/2116857257245987236) · [the Chinese original](https://mp.weixin.qq.com/s/zoS7GlReWPhfCjENGxXCdg) · [the open prototype](https://github.com/deepseek-ai/dsh-superagent-prototype) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-superagent)
