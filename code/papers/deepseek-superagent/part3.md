---
title: "Which Messages Matter?"
description: "How a Super-agent throws away most of a noisy chat with plain code, asks a model about the rest, and sends each follow-up straight to the right Worker."
part: 3
covers: "§3, §3.1, §3.2 and Figures 5, 6 and 7"
date: 2027-01-02
tags: [agents, event-driven, proactive-agents, routing, llm]
---

"Where shall we eat lunch?"

"The new UI looks clean."

"The page sometimes goes blank when I switch sessions."

Three messages from one morning. Only one of them is work, and nobody wrote "please fix this" on it. How does a program find the one that matters, without reading every word of every chat with a costly model?

## A new kind of input {§3}

> [!PAPER] · §3
>
> **What it says:** "The agent's main input is no longer prompts that a human types into a session one at a time, but semi-structured events from the environment."
>
> **What it means:**
>
> A normal agent sleeps until you type. This one wakes up when something **happens**: a chat message, an email, a failed test, a review. "Semi-structured" means half form, half free text. The group, the sender and the time stand in fixed fields. The words themselves can be anything.

> [!DEFINITION] Trigger
> The essay's name for one event that can wake the agent: a message, an email, a reminder, a test result, a review comment.

Most of them deserve nothing at all. In the essay's own test, about 300 messages contained about 20 requests for work.

## Two gates, the cheap one first {§3.1}

> [!PAPER] · §3.1
>
> **What it says:** "Having a large model judge every event from scratch would add too much latency and use too much compute. Borrowing the Fast Path / Slow Path idea from computer systems, we treat large-model reasoning as a flexible but expensive Slow Path."
>
> **What it means:**
>
> Some questions need no intelligence. "Is this group on our list?" is a lookup in a short list. In our test below, code answers it in less than a millionth of a second. "Is this a real bug or only a joke?" needs somebody who understands. So ask the cheap question first, and the costly one only about what is left.

> [!PAPER] · §3.1 · Figure 5
> [![Three Triggers and two gates](/img/papers/deepseek-superagent/fig05-filtering.png)](/img/papers/deepseek-superagent/fig05-filtering.png)
>
> **What it says:** "Two-stage filtering: programmatic policies first screen out most irrelevant messages, and semantic policies judge the rest"
>
> **What it means:**
>
> These are our three messages. The lunch question comes from a group that nobody watches, so code drops it. The praise for the UI passes the first gate, because its group is watched. The model reads it and stays silent. The bug report passes both gates.

{{FIG:rk3_gate|The first gate looks at the envelope. Only the second one opens the letter.}}

The first gate can be set for each source, for example:

- "respond only to explicit requests"
- "treat as candidate events"
- "ignore"

The second gate is a text. Its rules are written in normal language in a prompt. So a person can add one at any time: "Do not react to jokes about the coffee machine."

### What does the cheap gate save?

Let $$N$$ be the number of messages, and $$p$$ the share that passes the first gate. One check by code takes $$c_{\text{code}}$$ seconds, and one model call takes $$c_{\text{model}}$$. Gate one checks every message, and only the share $$p$$ goes on to gate two:

$$
C = N \, c_{\text{code}} + p \, N \, c_{\text{model}}
$$

Code is so quick that the first term almost vanishes. So the cost falls to about $$p$$ times the cost of a model alone.

We built such a filter to check this. We wrote 40 short messages ourselves and marked 10 of them as work. Gate one is four lines of Python with a list of groups and a list of senders. Gate two is a small open model, Qwen2.5 with 1.5 billion weights, running on a Mac. It answers Yes or No.

```python
def fast(group, sender, text):
    if group not in WATCHED: return False   # a group that the agent does not watch
    if sender not in TEAM: return False     # a sender who is not on the list
    return True
```

[![Terminal: a filter of code and a small model, judged on 40 messages](/img/papers/deepseek-superagent/sa_part3_filter-run.png)](/img/papers/deepseek-superagent/sa_part3_filter-run.png)

{{FIG:filter|Our test on 40 messages. Code alone is free but lets small talk through. The model alone finds everything and raises four false alarms. Together they need 18 calls and make no mistake here.}}

**By hand.** 18 of 40 messages pass the first gate, so $$p = 18 / 40 = 0.45$$. With the gate in front, the model is needed 18 times and not 40 times. That saves 55% of the calls. (To compare the designs, we let the model judge all 40.)

{{SCENE:pp_sa_gates|Our 40 messages at the two gates. Switch one gate off and see what gets through.}}

Something else is more interesting. The model alone raised four false alarms.

Look at two of them: "My printer is broken again" in the lunch group, and "Please fix your SEO with our tool" from an advertising bot. Both **sound** like work. The code stopped them for a simple reason: wrong group, wrong sender. So the first gate does not only save time. It knows something that the text does not tell.

> [!WARNING] What this test does not show
> Forty messages, written by us, in one language, with one small model. A perfect score here means little. DeepSeek does not publish how many real messages its own filter drops, or how many it drops by mistake.

## Who gets the message? {§3.2}

A message has passed both gates. Now it must reach the right session. To see how, look at the same bug in two places.

> [!PAPER] · §3.2 · Figure 6
> [![Two Threads that tell one story](/img/papers/deepseek-superagent/fig06-threads.png)](/img/papers/deepseek-superagent/fig06-threads.png)
>
> **What it says:** "Thread example: consecutive Triggers under the same IM topic or GitHub Pull Request form a Thread"
>
> **What it means:**
>
> Thread 08 is the chat: Alice sees the blank page, Bob sees it too, Alice calls the agent. Thread 15 is the pull request that came out of it. It opens, a test fails, and a reviewer asks for one more check. Two Threads, one bug.

> [!DEFINITION] Thread
> A row of events that belong together because of where they happen: one chat topic, one pull request, one chain of emails.

When the reviewer asks for a null-check test case, who should read it? The Worker that fixed the bug, of course. It knows the code. Must the Router read it first, think, and pass it on?

> [!PAPER] · §3.2
>
> **What it says:** "When the Router layer creates a Worker Session for the first event in a Thread, that Worker subscribes to the Thread directly."
>
> **What it means:**
>
> To subscribe means: "send me everything that happens here from now on". It is like following a topic in a forum. The list of who follows what is a small table. So plain code can deliver the next message, and no model is asked.

> [!PAPER] · §3.2 · Figure 7
> [![The first event goes through the Router, later ones go straight to the Worker](/img/papers/deepseek-superagent/fig07-pass-through.png)](/img/papers/deepseek-superagent/fig07-pass-through.png)
>
> **What it says:** "Subscription and pass-through: the initial event goes through the Router layer to create a subscribed Worker, and follow-up events in the same Thread go directly to that Worker"
>
> **What it means:**
>
> The first message of a Thread takes the long way, drawn in grey. The Router creates a Worker, and the Worker follows the Thread. Later messages in this Thread take the thick blue line, as long as the Worker follows it. The essay calls it **pass-through**.

{{FIG:rk3_mail|The first letter goes to the front desk. After that, later letters of a Thread that the Worker follows go straight to the room.}}

Does the Router become blind now? No. It can still **see** every event. It only has nothing to **decide** about those that already have an owner. And if a message turns out to be about something new, the Worker hands it back. It can also stop following the Thread.

One Worker may follow several Threads, here 08 and 15. And one Thread may have several followers. That is how two Workers on one pull request hear about each other, without ever writing to each other.

### What does pass-through save?

We ran the simulated morning of [Part 2](part-2-router-and-workers.md) twice: once with every follow-up going through the Router, and once with pass-through. This run is only about routing, so it has no gates: all 300 messages come in. The 20 reports of the Workers count as decisions too.

[![Terminal: the Router's load with and without pass-through](/img/papers/deepseek-superagent/sa_part3_load-run.png)](/img/papers/deepseek-superagent/sa_part3_load-run.png)

{{FIG:load|Our simulation, mean of five mornings. The Router makes a third fewer decisions, and it reads less than half as much old history again.}}

Two things stand out. First, the middle task is not faster: 3.5 minutes both times. In our simulation the Router is never the slow part. Second, the history that is read again falls much more than the number of decisions does, from 97,761 to 44,841 units. Why more?

Think back to [the pile that is read again on every step](background-from-a-chat-window-to-an-always-on-agent.md). Each message that skips the Router saves one decision, though several decisions can share one call. In our simulation, it also never enters the Router's history. So every **later** call is shorter too. The saving counts twice. In the real design, the Router may still get a short notice, or look the message up later.

DeepSeek saw the same pattern with a real model. Without pass-through, its Router made about 30% more decisions, and all sessions together read about 37% more cached tokens. The tasks finished at about the same time. Those numbers belong to [Part 7](part-7-the-team-chat-test.md).

> [!WARNING] What this simulation does not show
> Our messages say which Thread they belong to. In a real chat, people answer in the wrong place and talk about two things at once. Then the table of Threads is wrong, and no code will notice. For that case, the essay has only the Worker, who can hand a message back or leave the Thread.

> [!TIP] Try it yourself
> A chat has 1,000 messages a day. The first gate lets 20% pass, and one model call takes 2 seconds. How many seconds of model time does the filter need? How many would a model alone need?

<details><summary>The answer</summary>

With the gate: $$0.2 \times 1{,}000 \times 2 = 400$$ seconds. Alone: 2,000 seconds. The gate saves 80%, exactly the share that it stops.

</details>

> [!WARNING] A common mistake
> "A better model makes the first gate useless." A perfect model would still need to be told which groups it may listen to. And it would still have to read every message about lunch. In our test, each one costs a call.

> [!TAKEAWAYS]
> - Events wake the agent, not prompts. Most events deserve no answer.
> - Gate one is code and looks at the group and the sender. Gate two is a model and reads the meaning.
> - Cost = messages × code time + share that passes × messages × model time.
> - A Thread is a row of events in one place. A Worker follows the Threads of its task.
> - Pass-through keeps the Router's history short. In our runs and in DeepSeek's test, the middle time hardly changed.

## Check yourself

<details><summary>Why did code stop a false alarm that the model raised?</summary>

The message sounded like work, but it came from a group or a sender that the agent does not follow. That fact is not in the text.

</details>

<details><summary>Why does pass-through save more reading than decisions?</summary>

In our simulation, a message that skips the Router is missing from every later call of the Router too.

</details>

<details><summary>Which path does the first failed test of a new pull request take, if its Worker already follows it?</summary>

The fast path: code delivers it straight to that Worker.

</details>

The message has arrived. But how much of the story around it should the model see? [Part 4](part-4-what-goes-into-the-window.md) packs the suitcase.

## The page on one map

{{MAP:part-3-which-messages-matter}}

## The essay and the code

[The essay, §3](https://x.com/DeepSeekHarness/status/2116857257245987236) · [the open prototype](https://github.com/deepseek-ai/dsh-superagent-prototype) · [sa_part3_filter.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/deepseek-superagent/sa_part3_filter.py) · [sa_part3_load.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/deepseek-superagent/sa_part3_load.py)
