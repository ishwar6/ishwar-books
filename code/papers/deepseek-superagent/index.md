---
title: "Exploring Super-agent Design: Towards a More Autonomous Agent System"
short: Super-agent
description: "DeepSeek's essay about one agent that serves a whole team, all day, without being asked. Short parts, with the essay's own figures, small worked examples and code you can run."
authors: [Yujia Qiao]
org: DeepSeek Harness team
year: 2026
venue: Web essay, October 2026
url: https://x.com/DeepSeekHarness/status/2116857257245987236
code: https://github.com/deepseek-ai/dsh-superagent-prototype
accent: "#4d6bfe"
date: 2027-01-02
parts: 9
tags: [deepseek, agents, multi-agent, proactive-agents, orchestration, llm]
learn:
  - "Why your attention, and not the model, limits how many agents you can use"
  - "How one Router and many Workers talk with one voice and work side by side"
  - "How an agent sorts hundreds of messages and finds its way back to an old task"
  - "How it starts before it is asked, and survives a closed laptop"
  - "What DeepSeek's small tests show, and what stays open"
---

## Why this essay

Imagine five people with one chat and one code repository. In the morning that we simulate, 300 messages arrive in an hour, and 20 of them ask for work. An agent that must be opened, asked and watched cannot help here, because the watching is the work.

DeepSeek's Harness team describes another kind of agent. It sits in the chat like a colleague. It hears everything, answers briefly, and does its work in rooms that nobody sees. The essay has no new theory. It takes old ideas from computers and puts them around a language model.

**Short on time?** [The whole paper on one page](sa-the-whole-paper-on-one-page.md) tells it all in about 17 minutes.

## The series on one map

## The parts

Each part takes 15 minutes at most. One busy morning of a small team runs through all of them. Start with [the background page](background-from-a-chat-window-to-an-always-on-agent.md) if words like session and context window are new to you.

**The idea**

1. [**The ceiling is your attention**](part-1-the-attention-ceiling.md): why five agents can be too many, and the whole design in one picture. §1.
2. [**One Router, many Workers**](part-2-router-and-workers.md): a front desk and quiet rooms behind it. §2.

**From a message to an action**

3. [**Which messages matter?**](part-3-which-messages-matter.md) Two gates, and a direct line to the right Worker. §3.1 and §3.2.
4. [**What goes into the window?**](part-4-what-goes-into-the-window.md) Near things in, a pointer to the rest. §3.3.
5. [**Act early, and keep talking**](part-5-act-early-and-keep-talking.md): a fix before anybody asks, and answers while the tests run. §3.4 and §4.

**Day and night**

6. [**Never offline**](part-6-never-offline.md): a killed process, a sleeping laptop, and a guard outside. §5 and §6.

**Does it work?**

7. [**The team chat test**](part-7-the-team-chat-test.md): four designs, five runs, and one run that spoils the tail. §7.1.
8. [**Can one Router keep up?**](part-8-can-one-router-keep-up.md) Why reading many messages at once helps. §7.2.
9. [**Open problems, and the agents you know**](part-9-open-problems-and-the-agents-you-know.md): memory, safety, and dots, Muse and Instinct. §8 and §9.

## What you need first

Nothing but curiosity. If you want to see how a language model reads and writes, [this page on inference](/writings/llm-inference-1-prefill-and-decode/) helps with Part 8. For agents that think in loops, see [the chapter on reasoning](/books/agentic-systems/03-reasoning-patterns/).
