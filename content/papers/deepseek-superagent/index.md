---
title: "Exploring Super-agent Design: Towards a More Autonomous Agent System"
short: Super-agent
description: "DeepSeek Harness's essay on one always-on agent for a whole team: a Router, Workers, events instead of prompts, and what OpenAI, Meta and Instinct ship."
authors: [Yujia Qiao]
org: DeepSeek Harness team
year: 2026
venue: DeepSeek Harness essay (WeChat, and X Article in English)
url: https://x.com/DeepSeekHarness/status/2116857257245987236
code: https://github.com/deepseek-ai/dsh-superagent-prototype
accent: "#5b8def"
date: 2026-11-19
parts: 2
draft: true
tags: [agents, super-agent, multi-agent, proactive-agents, harness-engineering]
learn:
  - "Why the limit on running many agent tasks is now human attention, not the model"
  - "The two-level architecture: a Router that talks to people and assigns work, and Workers that do it in parallel"
  - "How an always-on agent turns a noisy stream of chat, GitHub and CI messages into a few decisions: Triggers, two-stage filtering, Threads and pass-through"
  - "How it keeps context small but recoverable: Inline & Spill and Chain of Recall"
  - "Full-duplex loops, separate compute, state and environment, and a Watchdog that checks progress"
  - "What DeepSeek's small experiments show, what they cannot show, and what our own simulation adds"
  - "How the essay maps onto OpenAI's dots, Meta's Muse and Instinct, and what none of them disclose"
---

## Why this essay

Coding agents can now finish one task with little help. The trouble starts when you give them ten. Each task lives in its own chat window, and you are the one who switches between them, remembers what each one knows, and answers every question. DeepSeek's team writes that a person can usually follow only 3 to 5 active sessions at once. So the limit on many tasks is no longer the model. It is your attention.

The essay proposes a **Super-agent**: one always-on agent that a whole team talks to in its group chat and on GitHub. Inside, a **Router** talks to people and hands out work, and many **Workers** do the work at the same time. It listens to events instead of waiting for prompts, keeps its context small but able to grow on demand, and keeps running when your laptop sleeps. The team runs one internally and published a small open prototype. The essay itself says it discusses architectural ideas, not a tour of DeepSeek Harness's current features.

"Super" does not mean smarter: a team member explained it as one level above the working agents, the way a subagent is one level below.

## How the two parts are organised

1. **[One Agent, Many Tasks](part-1-one-agent-many-tasks.md)**: §1 to §3 and Figures 1 to 9. The attention ceiling, the four characteristics, the Router and Workers, Triggers, filtering, Threads, pass-through, Inline & Spill, Chain of Recall, and acting ahead.
2. **[Always On, Tested, and the Agents You Know](part-2-always-on-tested-and-the-agents-you-know.md)**: §4 to §9 and Figures 10 to 14. Full-duplex loops, separating compute, state and environment, the Watchdog, the experiments and their limits, the open problems, and how the design compares with OpenAI's dots, Meta's Muse and Instinct.

Both parts follow one running example: a busy morning for a small development team. Requests, chatter and CI messages all arrive at one agent at once.

## How to read the boxes

- A **teal "From the paper" box** quotes the essay. The essay was published as a web article, in Chinese first and then in DeepSeek's own English, which DeepSeek says is a machine translation. Quotes come from that official English. Where a box shows a figure, it is DeepSeek's own English figure, cropped; click it to see it at full size. The one exception is the results table: DeepSeek's English gives it as text, so we show the Chinese original's image and quote the official English table. **What it says** gives the essay's words. **What it means** explains them.
- A **yellow definition box** explains a technical word the first time it occurs.
- The small **Paper §3** tag above a heading tells you which section of the essay you are reading.
- **Our simulation** boxes and charts come from a small Python script of ours. It is not DeepSeek's experiment, and every chart made from it says so.
- A **green "Key takeaways" box** ends each part.

Product facts in Part 2 carry a label: **company-stated** (the company's own docs, posts or terms), **press-reported** (a news outlet, not confirmed by the company) or **not disclosed** (we looked and found nothing).

The script is in [`code/papers/deepseek-superagent`](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-superagent). It runs in about a second, calls no model and needs no key.

## What you need to know first

It helps to know what a language model is and what an agent loop does: the model thinks, calls a tool, reads the result, and repeats. The [reasoning patterns chapter](/books/agentic-systems/03-reasoning-patterns/) of the Agentic Systems book explains that loop. Parts 1 and 2 mention prefill and cached tokens; [How an LLM Writes: Prefill and Decode](/writings/llm-inference-1-prefill-and-decode/) explains them.
