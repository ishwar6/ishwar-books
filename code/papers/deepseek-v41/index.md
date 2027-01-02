---
title: "DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression"
short: DeepSeek-V4.1
description: "The September 2026 paper about a model whose memory of a long text is four times smaller than before. Short parts, with the paper's own pages, small worked examples and code you can run."
authors: [DeepSeek-AI]
org: DeepSeek-AI
year: 2026
venue: arXiv 2026
arxiv: "2609.19969"
code: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
accent: "#4d6bfe"
date: 2027-01-02
parts: 15
tags: [deepseek, kv-cache, long-context, mixture-of-experts, agents, llm]
learn:
  - "Why agents read much more than they write, and why memory is then the bottleneck"
  - "How 40 layers live from four stored lists, and how half of the model is enough for reading"
  - "How a number fits into four bits, and why lost windows can be made again"
  - "How one model learns to think briefly or for long, set by a number"
  - "How to train by trial without waiting, and how to read the results with care"
---

## Why this paper

An agent reads a file, writes one line, reads the answer, and writes one line again. So it reads far more than it writes, and it must remember everything in between. That memory is called the KV cache. It fills the chips and the disks of a server.

DeepSeek-V4 had already made it small. This paper makes it small again: 890 bytes for each token in place of 3,514. The idea behind it is simple. For each thing that is stored, ask whether somebody else already has it, and whether it can be made again.

**Short on time?** [The whole paper on one page](v41-the-whole-paper-on-one-page.md) tells it all in about 18 minutes.

## The series on one map

## The parts

Each part takes 15 minutes at most and follows the paper's own order. Start with [the road to V4.1](background-the-road-to-v4-1.md) if you want the story first.

**The idea and the machine**

1. [**The big idea**](part-1-the-big-idea.md): why agents drown in memory, and the three cuts.
2. [**The whole machine**](part-2-the-whole-machine.md): each part of V4.1, with its weights counted.

**A smaller memory**

3. [**Read with half the model**](part-3-read-with-half-the-model.md): the causal encoder and decoder, Equation 1.
4. [**One memory for many layers**](part-4-one-memory-for-many-layers.md): four lists for 40 layers.
5. [**Only the last 128**](part-5-only-the-last-128.md): windows that are made again and not stored.
6. [**Four bits for the memory**](part-6-four-bits-for-the-memory.md): a number format built by hand.

**Faster and larger**

7. [**Read the stream once**](part-7-read-the-stream-once.md): four shortcuts in a single walk, Equations 2 to 6.
8. [**Look up and guess ahead**](part-8-look-up-and-guess-ahead.md): a table of phrases, and guesses that are checked.
9. [**Balanced steps for big tables**](part-9-balanced-steps-for-big-tables.md): a new optimizer, Equation 7 and Algorithm 1.
10. [**The engine room**](part-10-the-engine-room.md): send, load and calculate at the same time.

**Practice**

11. [**Worlds to practise in**](part-11-worlds-to-practise-in.md): tasks, sandboxes, and agents that cheat.
12. [**A dial for thinking**](part-12-a-dial-for-thinking.md): Equations 8 to 17, checked with numbers.
13. [**Training without waiting**](part-13-training-without-waiting.md): what to do with very long answers.

**What came out**

14. [**Results**](part-14-results.md): the big tables, counted again.
15. [**Teams and limits**](part-15-teams-and-limits.md): several agents on one job, and what may still go wrong.

## What this series does not cover

Three topics of the paper are left out here: how the attention picks its entries (Section 2.3.2 and Figure 5), how that picking is trained (Section 3.1.2), and the recipe of the pre-training (Sections 4.1 and 4.2.2). Three other pages of this site are close to them: [sparse attention in V3.2](/writings/deepseek-5-sparse-attention-and-v3-2), [V4 and V4.1](/writings/deepseek-6-v4-and-v4-1), and [one cache for many layers](/writings/deepseek-one-cache-for-many-layers).

## What you need first

You need to know roughly what attention is. [Part 3 of the Transformer series](/papers/transformer/part-3-attention) builds it from zero. [The V4 series](/papers/deepseek-v4) explains the model that this one grew out of, but each page here also stands alone.
