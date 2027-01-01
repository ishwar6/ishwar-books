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

## The eleven parts

Each part is short, 15 minutes at most, and follows the paper's own order. New parts appear one at a time.

1. [**The big idea**](part-1-the-big-idea.md): three problems, three answers, and a test on a small real model.
2. [**The lightning indexer**](part-2-the-lightning-indexer.md): the small scorer, Equation 1, timed at its real size.
3. **Top-k selection and MLA** (coming soon): Equation 2, Figure 2 and Appendix A.
4. **Teaching the indexer** (coming soon): Equations 3 and 4.
5. **Quality and cost** (coming soon): did it get worse, and how much cheaper is it?
6. **GRPO and the KL fix** (coming soon): Equations 5 to 7.
7. **Keeping practice stable** (coming soon): Equations 8 and 9, and two rules for sampling.
8. **Thinking with tools** (coming soon): what to remember between tool calls.
9. **Practice tasks for agents** (coming soon): how 1,827 small worlds were made.
10. **Results** (coming soon): the full tables, read with care.
11. **Speciale, long searches and limits** (coming soon): more thinking, more steps, and what is still missing.

## What you need first

You need to know roughly what attention is. [Part 3 of the Transformer series](/papers/transformer/part-3-attention) builds it from zero. For Parts 6 and 7, [the R1 series](/papers/deepseek-r1) explains GRPO.
