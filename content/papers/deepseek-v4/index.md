---
title: "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence"
short: DeepSeek-V4
description: "The April 2026 paper about a model that can read a million tokens without drowning in its own memory. Short parts, with the paper's own pages, small worked examples and code you can run."
authors: [DeepSeek-AI]
org: DeepSeek-AI
year: 2026
venue: arXiv 2026
arxiv: "2606.19348"
code: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro
accent: "#4d6bfe"
date: 2027-01-01
parts: 13
tags: [deepseek, long-context, compressed-attention, mixture-of-experts, muon, llm]
learn:
  - "Why a million tokens fill the memory, and how short summary cards fix it"
  - "How two kinds of cards and a small window of full pages work together"
  - "How V4 mixes four copies of its shortcut by strict rules, and how the Muon optimizer works"
  - "How many specialists become one model"
  - "What the results show, and when a gap may be only luck"
---

## Why this paper

A model that reads a long text keeps notes about each word. For a very long text, these notes can need more memory than the model itself. DeepSeek-V4 writes short cards about the whole text, and also keeps the newest 128 tokens in full.

Around this idea, the paper changes almost everything else: the shortcuts between the layers, the optimizer, the programs on the chips, and the last steps of training. There are two sizes, Flash and Pro.

## The series on one map

**Short on time?** [The whole paper on one page](v4-the-whole-paper-on-one-page.md) tells it all in about 18 minutes.

## The parts

Each page takes 15 minutes at most and follows the paper's own order. Start with [the road to V4](background-the-road-to-v4.md) if you want the story first.

**The idea and the machine**

1. [**The big idea**](part-1-the-big-idea.md): the notes that grow with each word, measured on a small real model.
2. [**The whole machine**](part-2-the-whole-machine.md): every part of V4, with its weights counted.
3. [**Safer shortcuts**](part-3-safer-shortcuts.md): mHC, Equations 1 to 8, with real matrices from V4.

**Reading a million tokens**

4. [**Compressed sparse attention**](part-4-compressed-sparse-attention.md): one card for four tokens, Equations 9 to 19.
5. [**Heavily compressed attention**](part-5-heavily-compressed-attention.md): one card for 128 tokens, Equations 20 to 27.
6. [**The memory bill**](part-6-the-memory-bill.md): the bytes for each token, and what goes to the disk.

**Learning and computing**

7. [**Muon**](part-7-the-muon-optimizer.md): every direction gets a voice, Equation 28, in a race against AdamW.
8. [**The engine room**](part-8-the-engine-room.md): chips that never wait, and answers that repeat bit by bit.

Part 9 of the plan, on pre-training (Sections 4.1, 4.2.2, 4.2.3 and 4.3, with Table 1), is not written.

**From specialists to one model**

10. [**Habits**](part-10-specialists-and-habits.md): how long to think, what to remember, how to call a tool.
11. [**One student, many teachers**](part-11-one-student-many-teachers.md): distillation, Equation 29.
12. [**Small numbers and pulled plugs**](part-12-small-numbers-and-interruptions.md): four bits for each expert weight, and answers that survive a stop.

**What came out**

13. [**Results**](part-13-results.md): the big tables, and how to read a score.
14. [**Real work and limits**](part-14-real-work-and-limits.md): writing, search, office and code, and what is still open.

## What you need first

You need to know roughly what attention is. [Part 3 of the Transformer series](/papers/transformer/part-3-attention) builds it from zero. Parts 4 to 6 build on [the V3.2 series](/papers/deepseek-v32).
