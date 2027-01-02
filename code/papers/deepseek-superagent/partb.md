---
title: "From a Chat Window to an Always-On Agent"
description: "What an agent is, why its memory fills up with every step, where DeepSeek's essay on the Super-agent comes from, and five old computer ideas it borrows."
label: Background
covers: "Title, the note at the top, §9"
date: 2027-01-02
tags: [agents, multi-agent, proactive-agents, context-window, llm]
---

Alice, Bob and three friends build a desktop chat app. At nine in the morning their group chat wakes up. Somebody wants new font settings. Somebody reports a bug. Two people talk about lunch.

Among them sits one more member: a computer program that can read, write code and answer. Who should it listen to? What should it remember? And what happens when Bob closes his laptop?

DeepSeek's Harness team wrote an essay about exactly this program. Before we open it, we need a few words. This page gives them, and it starts with a loop.

## An agent is a loop

A language model alone only writes text. To do work, it needs hands. So we put a small program around it:

1. The model **thinks** and writes what it wants to do, for example "run the tests".
2. The program **does** it: it runs the tests.
3. The result goes back to the model, which **looks** at it and thinks again.

{{FIG:rkb_loop|The loop of an agent. Each round adds one more sheet to the pile. In this simple loop, the model reads the whole pile every time.}}

This goes on until the model writes an answer instead of an action. The loop is often called **ReAct**, short for reasoning and acting, after [a paper from 2022](https://arxiv.org/abs/2210.03629).

> [!DEFINITION] Tool call
> A request that the model writes in a fixed form, such as `run("npm test")`. The program around the model carries it out.

> [!DEFINITION] Session
> One running conversation with its own history: the messages, the model's answers, and every tool call with its result. Two sessions do not see each other's history.

> [!DEFINITION] Context window
> All the text that a model can read in one call. What is not in it does not exist for the model.

The program around the model has a name too: the **harness**. It keeps the history, calls the model, and runs the tools. DeepSeek Harness is such a program.

## The pile that is read again and again

Here is a fact that matters on almost every later page. A model keeps nothing in mind between two calls. So on each step, a simple harness hands it the whole history again. (A clever one shortens the history first. [Part 4](part-4-what-goes-into-the-window.md) is about that.)

How much reading is that in the simple case? We measure text in **tokens**. A token is a small piece of text: a word, a part of a word, or a punctuation mark.

Say that a session starts with $$P$$ tokens of fixed text, the instructions and the list of tools. Each step adds $$g$$ tokens.

Step 1 reads $$P$$. Step 2 reads $$P + g$$. Step 3 reads $$P + 2g$$. After $$n$$ steps, all calls together have read:

$$
R(n) = n P + g \left( 0 + 1 + 2 + \dots + (n-1) \right) = n P + g \, \frac{n (n-1)}{2}
$$

Where does the last fraction come from? Write the numbers 0 to $$n-1$$ in a row, and below them the same row backwards. Each column adds up to $$n - 1$$, and there are $$n$$ columns. That counts everything twice, so we take half.

**By hand.** Take $$P = 5{,}000$$, $$g = 1{,}000$$ and $$n = 10$$. The fixed part is $$10 \times 5{,}000 = 50{,}000$$. The growing part is $$1{,}000 \times 10 \times 9 / 2 = 45{,}000$$. Together: 95,000 tokens, although the history is only 15,000 tokens long at the end.

The term with $$n^2$$ wins in the end. Twice the steps means almost four times the reading. So what if we cut the same work into several short sessions? We let a small script walk through both cases and count:

[![Terminal: tokens read by one session, and by several short ones](/img/papers/deepseek-superagent/sa_partb_reread-run.png)](/img/papers/deepseek-superagent/sa_partb_reread-run.png)

{{FIG:reread|Our count, with 5,000 tokens of fixed text and 1,000 new tokens for each step. Two hundred steps in one session read 20.9 million tokens. In five sessions of 40 steps they read 4.9 million.}}

With $$k$$ equal sessions, each one has $$n/k$$ steps, and the total is:

$$
R(n, k) = n P + g \, \frac{n}{2} \left( \frac{n}{k} - 1 \right)
$$

For 200 steps in 5 sessions, this gives $$1{,}000{,}000 + 1{,}000 \times 100 \times 39 = 4{,}900{,}000$$, as in the picture. One long session reads 4.3 times as much.

{{SCENE:pp_sa_reread|Each thin wall is one model call, as high as the text it reads. Cut the work into 2, 5 or 10 sessions and watch the ramp fall. Turn it to look along the sessions.}}

> [!WARNING] What this count does not show
> We called no model and chose the sizes ourselves. Many providers keep the repeated beginning of a text in a cache and charge less for it. So 4.3 times the tokens need not mean 4.3 times the price. And short sessions have a cost of their own: none of them knows what the others know.

Keep that last sentence in mind. The whole essay grows out of it.

## The essay {§Title}

> [!PAPER] · The note at the top
>
> **What it says:** "This article discusses architectural ideas. It is not an introduction to existing features of DeepSeek Harness."
>
> **What it means:**
>
> The essay is called "Exploring Super-agent Design: Towards a More Autonomous Agent System". It is a careful drawing of a building, with a small model of it. It is not a tour of a finished house. One such agent runs inside DeepSeek, and a small open version exists. Some parts of the drawing are plans for later, and the open version does not have them.

It came out in Chinese on 31 October 2026, and one day later in English on X. The English version says at the top that it is a machine translation. We quote that version, because it is DeepSeek's own.

Together with the essay, DeepSeek put a small program on GitHub, `dsh-superagent-prototype`. Its README calls it a "research prototype for reference only". It looks after one GitHub repository. We read its code on many pages, and say each time that it is the prototype and not the essay.

What does "super" mean? It does not mean very clever. A team member explained it in a post that [another account retold in English](https://x.com/ZhihuFrontier/status/2117074480636010559). A subagent sits one level below the working agent. A Super-agent sits one level above it.

## Old ideas in a new place {§9}

> [!PAPER] · §9
>
> **What it says:** "Rather than proposing new theory, this design applies classic engineering ideas from computer systems to building agent systems."
>
> **What it means:**
>
> The authors say openly that the ideas are old. Engineers have used them for decades in chips, databases and operating systems. What is new is the place. A model call is slow and costly, a context window is small, and events arrive at any time. Those are old problems in new clothes.

{{FIG:rkb_ideas|Five ideas that computers have used for a long time, and what each one becomes in a Super-agent.}}

Here they are, each in one or two sentences:

- **Fast path and slow path.** Common cases take a short, simple way. Only rare ones take the slow, general way. [Part 3](part-3-which-messages-matter.md) uses this to sort messages.
- **Cache.** Keep a little of what you will need soon close to you, and the rest far away. In [Part 4](part-4-what-goes-into-the-window.md), the context window is the small, close place.
- **Speculative execution.** A chip guesses what comes next and starts early. If the guess was wrong, it throws the work away. [Part 5](part-5-act-early-and-keep-talking.md) does this with bug fixes.
- **Compute apart from storage.** The machine that calculates keeps nothing that would be missed, so you can replace it at any time. [Part 6](part-6-never-offline.md) does this with the loop.
- **Watchdog.** A small, separate clock checks that the big machine still works. In Part 6, the clock becomes an agent that also judges progress.

## Where each part of the essay is explained

{{FIG:map|The essay's sections, and the page of this series that reads each one.}}

Our own small tests stand beside the essay's claims. Each one is labelled as ours. None of them repeats DeepSeek's experiments, and none of them proves that DeepSeek's numbers are right. They let you watch the mechanism move.

> [!TIP] Try it yourself
> A session starts with 2,000 tokens, and each step adds 500. How many tokens do 4 steps read in total? And 8 steps?

<details><summary>The answer</summary>

4 steps: $$4 \times 2{,}000 + 500 \times 4 \times 3 / 2 = 8{,}000 + 3{,}000 = 11{,}000$$. 8 steps: $$16{,}000 + 500 \times 8 \times 7 / 2 = 16{,}000 + 14{,}000 = 30{,}000$$. Twice the steps, 2.7 times the reading.

</details>

> [!WARNING] A common mistake
> "The model remembers our conversation." It does not. The harness stores the conversation and sends it again. That is why one long chat becomes slow and costly, and why somebody must decide what goes into it.

> [!TAKEAWAYS]
> - An agent is a loop: the model thinks, a program acts, the model looks at the result.
> - A session is one history. If each step reads the whole history again, the total reading grows with the square of the steps.
> - In our count, 200 steps in one session read 20.9 million tokens, and 4.9 million in five sessions.
> - DeepSeek's essay appeared on 31 October 2026 in Chinese. It describes ideas, not product features.
> - "Super" means one level above the working agents. It does not mean smarter.

## Check yourself

<details><summary>Why does a session read much more than its own length?</summary>

In a simple loop, each call reads the whole history so far. A message that came in at step 1 is read again at step 2, step 3, and so on.

</details>

<details><summary>What do you lose when you cut one session into five?</summary>

The shared memory. Each short session knows only its own part.

</details>

<details><summary>What does the harness do that the model cannot?</summary>

It keeps the history, calls the model, and carries out the tool calls.

</details>

Now the friends have five such sessions open at once, and a new problem appears. It is not the machine that gets tired. [Part 1](part-1-the-attention-ceiling.md) is about the person.

## The page on one map

{{MAP:background-from-a-chat-window-to-an-always-on-agent}}

## The essay and the code

[The essay in English](https://x.com/DeepSeekHarness/status/2116857257245987236) · [the Chinese original](https://mp.weixin.qq.com/s/zoS7GlReWPhfCjENGxXCdg) · [the open prototype](https://github.com/deepseek-ai/dsh-superagent-prototype) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-superagent)
