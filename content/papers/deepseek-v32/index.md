---
title: "DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models"
short: DeepSeek-V3.2
description: "The December 2025 paper that taught a large model to read only the tokens that matter, then to practise longer and work with tools. Short parts, with the paper's own pages, small worked examples and code you can run."
authors: [DeepSeek-AI]
org: DeepSeek-AI
year: 2025
venue: arXiv 2025
arxiv: "2512.02556"
code: https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/tree/main/inference
accent: "#4d6bfe"
date: 2027-01-01
parts: 11
tags: [deepseek, sparse-attention, reinforcement-learning, agents, llm]
learn:
  - "Why long texts cost a model so much, and how reading fewer tokens fixes it"
  - "How the lightning indexer finds the tokens that matter without reading everything"
  - "How DeepSeek keeps long reinforcement learning stable"
  - "How a model learns to think while it uses tools"
  - "What the results show, and what V3.2 still cannot do"
---

## Why this paper

A language model rereads the whole text each time it writes a word. This is why long texts are slow and expensive. DeepSeek-V3.2 adds a small, cheap scorer that picks the tokens worth reading, and the model reads only those.

The paper then spends the savings on practice: more reinforcement learning, kept stable, and thousands of tasks that need tools.

## The series on one map

**Short on time?** [The whole paper on one page](v32-the-whole-paper-on-one-page.md) tells it all in about 18 minutes.

## The parts

Each page takes 15 minutes at most and follows the paper's own order. Start with [the road to V3.2](background-the-road-to-v32.md) if you want the story first.

**Reading less**

1. [**The big idea**](part-1-the-big-idea.md): three problems, three answers, and a test on a small real model.
2. [**The lightning indexer**](part-2-the-lightning-indexer.md): the small scorer, Equation 1, timed at its real size.

Parts 3 and 4 of the plan, on picking the tokens and training the indexer (Equations 2 to 4), are not written. [Our page on sparse attention and V3.2](/writings/deepseek-5-sparse-attention-and-v3-2) covers both subjects.

5. [**Quality and cost**](part-5-quality-and-cost.md): did it get worse, and how much cheaper is it?

**Practising more**

6. [**GRPO**](part-6-grpo-and-the-kl-fix.md): learning from a group of answers, Equations 5 and 6. Then [**the KL fix**](v32-the-kl-fix.md), Equation 7.
7. [**Keeping RL stable**](part-7-keeping-rl-stable.md): when to ignore an old mistake, Equations 8 and 9. Then [**Keep Routing and the sampling mask**](v32-keep-routing-and-mask.md).

**Working with tools**

8. [**Thinking with tools**](part-8-thinking-with-tools.md): what to remember between tool calls. Then [**the cold start**](v32-cold-start.md), where the first good tries come from.
9. [**Practice tasks for agents**](part-9-practice-tasks-for-agents.md): 85,267 small exams. Then [**the trip-planning task**](v32-trip-planning-task.md), and [**do the invented tasks work?**](v32-do-the-tasks-work.md)

**What came out**

10. [**Results**](part-10-results.md): how to read the tables with care.
11. [**Speciale**](part-11-speciale-long-searches-and-limits.md): what happens when a model may think longer. Then [**long searches and limits**](v32-long-searches-and-limits.md).

## What you need first

You need to know roughly what attention is. [Part 3 of the Transformer series](/papers/transformer/part-3-attention) builds it from zero. For Parts 6 and 7, [the R1 series](/papers/deepseek-r1) explains GRPO.
