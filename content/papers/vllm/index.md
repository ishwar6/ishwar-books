---
title: "Efficient Memory Management for Large Language Model Serving with PagedAttention"
short: vLLM
description: "The 2023 paper behind vLLM: it stores the memory of each chat request in small blocks, the way an operating system stores memory in pages, and serves 2 to 4 times more requests on the same GPU. Read with the paper's own text and real code."
authors: [Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica]
org: UC Berkeley, Stanford, UC San Diego
year: 2023
venue: SOSP 2023
arxiv: "2309.06180"
code: https://github.com/vllm-project/vllm
accent: "#5b9bd5"
date: 2026-10-19
parts: 6
tags: [llm-serving, inference, kv-cache, gpu-memory, systems]
learn:
  - "Why a language model on a GPU is limited by memory, not by arithmetic, when it writes text"
  - "What the KV cache is, how large it gets, and why it grows and shrinks with every request"
  - "Why storing each request's cache in one contiguous chunk wastes 60% to 80% of the memory"
  - "PagedAttention: attention over keys and values stored in small blocks, as an operating system stores pages"
  - "How vLLM shares blocks between samples, schedules and preempts requests, and runs on many GPUs"
  - "What the experiments show: 2 to 4 times the throughput of earlier systems at the same latency"
  - "How to build a small paged KV cache and serving loop yourself, in Python"
---

## Why this paper

A chatbot answers one word at a time. To write the next word, the model looks back at every earlier word of the conversation, so it keeps a record of them in GPU memory: the **KV cache**. Thousands of people send requests at the same time, and the GPU can serve many of them together only if their caches fit in memory.

This paper shows that the serving systems of 2023 wasted most of that memory. They reserved one large chunk per request, sized for the longest possible answer. The authors borrow an idea from operating systems: cut memory into small pages and hand them out on demand. The result is **PagedAttention** and the serving engine **vLLM**, which serves 2 to 4 times more requests on the same hardware. vLLM became one of the most used open-source engines for serving language models.

## How the six parts are organised

**Short on time?** [The whole paper on one page](vllm-the-whole-paper-on-one-page.md) tells it all in about 16 minutes.

**Before Part 1 (optional), two short pages:**

- **[The KV Cache](background-the-kv-cache-and-paging.md)**: how attention uses keys and values, and why a model keeps them.
- **[Paging](vllm-paging.md)**: how an operating system hands out memory in small pages.

Then read the pages in this order. Each takes 8 to 14 minutes and answers one question.

1. **The Big Idea**, in four pages:
   - 1.1 **[The Big Idea](part-1-the-big-idea.md)**: title, abstract, §1, Figure 1. How a server works, and why memory stops it.
   - 1.2 **[How Large Is the KV Cache?](vllm-how-large-is-the-cache.md)**: §1. What the cache saves and what it costs, measured.
   - 1.3 **[Where the Memory Is Wasted](vllm-where-the-memory-is-wasted.md)**: §1, Figure 2. Booked for the longest answer, and mostly empty.
   - 1.4 **[Pages for the KV Cache](vllm-pages-for-the-kv-cache.md)**: §1, Figure 4. The fix in the paper's own words, and the map of vLLM.
2. **Why Memory Is the Bottleneck**, in five pages:
   - 2.1 **[What a Model Must Remember](part-2-why-memory-is-the-bottleneck.md)**: §2.1, Equations 1 to 3. Query, key and value.
   - 2.2 **[Reading Is Fast, Writing Is Slow](vllm-reading-is-fast-writing-is-slow.md)**: §2.2. Why one token leaves the GPU idle.
   - 2.3 **[Batching](vllm-batching.md)**: §2.3. Let requests come and go at every step.
   - 2.4 **[Three Memory Challenges](vllm-three-memory-challenges.md)**: §3. Large, shareable, and of unknown length.
   - 2.5 **[Three Kinds of Waste](vllm-three-kinds-of-waste.md)**: §3.1, Figure 3. Every slot counted.
3. **PagedAttention**, in four pages:
   - 3.1 **[One Memory, Scattered Blocks](part-3-pagedattention.md)**: §4, Figure 4. What each part of vLLM does.
   - 3.2 **[Attention, Block by Block](vllm-attention-block-by-block.md)**: §4.1, Equation 4, Figure 5. Why the answer stays the same.
   - 3.3 **[The Block Table](vllm-the-block-table.md)**: §4.2, §4.3, Figure 6. How a request grows.
   - 3.4 **[Many Requests in One Pool](vllm-many-requests-in-one-pool.md)**: §4.3, Figure 7. Free blocks fit anyone, and how large a block should be.
4. **Sharing, Scheduling and Many GPUs**, in five pages:
   - 4.1 **[Many Answers, One Prompt](part-4-sharing-scheduling-and-many-gpus.md)**: §4.4, Figure 8. Reference counts and copy-on-write.
   - 4.2 **[Beam Search and Shared Prefixes](vllm-beam-search-and-shared-prefixes.md)**: §4.4, Figures 9 and 10. Sharing that changes at every step.
   - 4.3 **[When Memory Runs Out](vllm-when-memory-runs-out.md)**: §4.5. Wait, swap or compute again.
   - 4.4 **[One Model on Many GPUs](vllm-one-model-on-many-gpus.md)**: §4.6. One block table for all.
   - 4.5 **[The Kernels and Three Small Calls](vllm-kernels-and-three-calls.md)**: §5. Fused kernels, and fork, append, free.
5. **The Experiments**, in six pages:
   - 5.1 **[How to Test a Server](part-5-the-experiments.md)**: §6.1, Table 1, Figure 11. The setup and the one number.
   - 5.2 **[The Baselines and a Small Simulator](vllm-baselines-and-simulator.md)**: §6.1. Who books how much.
   - 5.3 **[Latency Against Load](vllm-latency-against-load.md)**: §6.2, Figure 12. Flat, then a wall.
   - 5.4 **[Why It Is Faster](vllm-why-it-is-faster.md)**: §6.2, Figure 13. More requests at once.
   - 5.5 **[Sharing, Measured](vllm-sharing-measured.md)**: §6.3 to §6.5, Figures 14 to 17.
   - 5.6 **[The Ablations and the Limits](vllm-ablations-and-limits.md)**: §7 to §10, Figures 18 and 19. The price, and when not to use it.
6. **Build It from Scratch**, in five pages:
   - 6.1 **[A Cache in Blocks](part-6-build-it-from-scratch.md)**: the map, one tensor, and Equation 4 as a loop.
   - 6.2 **[Block Tables in Code](vllm-block-tables-in-code.md)**: the bookkeeper, and Figures 6 and 7 again.
   - 6.3 **[Many Requests, One Pass](vllm-many-requests-one-pass.md)**: one list for all tokens, and shared blocks.
   - 6.4 **[The Scheduler and the Engine](vllm-scheduler-and-engine.md)**: who runs, who waits, and the loop.
   - 6.5 **[The Engine at Work](vllm-the-engine-at-work.md)**: 64 real requests, with and without blocks.

## How to read the boxes

- A **teal "From the paper" box** shows the exact lines of the paper as a highlighted screenshot. Click the screenshot to see it at full size. Under it, **What it says** gives the main words of the paper. **What it means** then explains those lines, and what the authors mean but do not write.
- A **yellow definition box** explains a technical word the first time it occurs. If you know the word, skip the box.
- The small **Paper §1** tag above a heading tells you which section of the paper you read.
- A **green "Key takeaways" box** ends each page with the facts to remember.

Code blocks show real code, and the output under a code block is what that code printed. The scripts are in [`code/papers/vllm`](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm). They run on a laptop with a small OPT model. The paper used NVIDIA A100 GPUs, and the pages say what that changes.

## What you need to know first

You need to know what a language model is and what a token is. Some Python helps. The [Transformer series](/papers/transformer/) explains attention, keys and values in depth, but each page defines what it uses.
