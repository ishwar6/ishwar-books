---
title: "Meta-Harness: End-to-End Optimization of Model Harnesses"
short: Meta-Harness
description: "The 2026 paper that lets a coding agent write the code around a language model, by reading every earlier attempt's code, scores and traces. Six parts in short pages, with the paper's own text, worked examples, and a small Meta-Harness loop built from scratch in Python."
authors: [Yoonho Lee, Roshen Nair, Qizheng Zhang, Kangwook Lee, Omar Khattab, Chelsea Finn]
org: Stanford, KRAFTON, MIT
year: 2026
venue: COLM 2026
arxiv: "2603.28052"
code: https://github.com/stanford-iris-lab/meta-harness-tbench2-artifact
accent: "#7fb069"
date: 2026-10-18
parts: 6
tags: [agents, harness-engineering, llm, optimization, coding-agents]
learn:
  - "What a harness is: the code that decides what a language model stores, retrieves and sees"
  - "Why the same model can score six times higher or lower with a different harness"
  - "Why earlier prompt optimizers fail here: they forget, see only a score, or squeeze feedback into a summary"
  - "The Meta-Harness loop: a proposer agent reads a filesystem of every earlier harness, its traces and its score, and writes the next one"
  - "What it found on text classification, math retrieval and TerminalBench-2, and what the ablations show"
  - "Where it can overfit, what it costs, and what later work changed"
  - "How to build a small harness-search loop yourself, with a scoring set and a held-out test set"
---

## Why this paper

A language model never works alone. Code around it decides what to remember, what to look up and what to show the model before each call. That code is the **harness**. Change the harness, and the same model can do much better or much worse on the same task.

Harnesses are mostly written by hand: a person reads failures, guesses a fix, and tries again. This paper asks whether an agent can do that job. Its system, **Meta-Harness**, gives a coding agent a folder with every earlier harness, the full record of how each one ran, and its score. The agent reads what it needs and writes a better harness. The paper tests this on three very different tasks and reports gains over hand-written harnesses on each.

**Short on time?** [The whole paper on one page](harness-the-whole-paper-on-one-page.md) tells it all in about 14 minutes.

## How the pages are organised

There are six parts. Each part has two to four short pages, and each page answers one question. Read them in this order, or open the page that you need.

**Background (optional).** What you need before the paper.

- [What a Harness Is](background-what-a-harness-is.md): the code around a model, built step by step.
- [Harnesses That People Write](harness-the-agent-loop.md): the agent loop, frameworks and memory.
- [Optimizers Before Meta-Harness](harness-optimizers-before.md): how prompts and programs were improved, and what those methods could not see.

1. **The idea** (abstract, §1, Figure 1)
   - [The Big Idea](part-1-the-big-idea.md): what the paper claims, and how to read its first figure.
   - [Same Model, Different Score](harness-same-model-different-score.md): four harnesses around one frozen model.
   - [Why the Optimizer Needs the Whole Record](harness-feedback-as-files.md): scores, summaries and full traces.
2. **The method** (§2, §3, Table 1, Figure 2, Algorithm 1)
   - [The Goal and the Loop](part-2-the-method.md): the goal as one formula, and the search loop.
   - [Algorithm 1 in Python](harness-algorithm-1-in-python.md): a complete small run.
   - [Why Search in Code](harness-why-search-in-code.md): why a folder and a coding agent.
3. **Text classification** (§4.1, Tables 2 to 5 and 9)
   - [The Results](part-3-text-classification.md): more accurate with less context.
   - [Against Other Optimizers](harness-against-other-optimizers.md): the same budget, and what the traces add.
   - [Two Harnesses That the Search Found](harness-two-found-harnesses.md): read line by line.
   - [The Found Harnesses, Tested](harness-the-found-harnesses-tested.md): do they help a small model?
4. **Math and terminal tasks** (§4.2, §4.3, Tables 6 and 7)
   - [Solved Problems as Help](part-4-math-and-terminalbench.md): which examples help with olympiad math.
   - [BM25](harness-bm25.md): how a word search scores a text, by hand.
   - [The Discovered Retriever](harness-the-discovered-retriever.md): four recipes, and a small test.
   - [TerminalBench-2](harness-terminalbench-2.md): one command that looks around first.
5. **Limits and later work** (§5, Appendix A)
   - [Does the Search Fool Itself?](part-5-limits-and-what-came-after.md): the luck of the best score.
   - [Inside a Search Run](harness-inside-a-search-run.md): the log of a real search.
   - [What Came After](harness-what-came-after.md): five later papers.
6. **Build it** (on a laptop)
   - [Files, Checks and a Folder](part-6-build-it-from-scratch.md): the fixed parts of the loop.
   - [The First Search](harness-the-scripted-search.md): fixed rules, and a lucky winner.
   - [A Small Model Writes the Harness](harness-a-small-model-as-proposer.md): what depends on the proposer.

## How to read the boxes

- A **teal "From the paper" box** shows the exact lines of the paper as a highlighted screenshot. Click the screenshot to see it at full size. Under it, **What it says** gives the main words of the paper. **What it means** then explains those lines, and what the authors mean but do not write. When the box shows a different paper, the box gives the name of that paper.
- A **yellow definition box** explains a technical word the first time it occurs. If you know the word, skip the box.
- The small **Paper §3** tag above a heading tells you which section of the paper you read.
- A **green "Key takeaways" box** ends each page with the facts to remember.

Code blocks show real code, and the output under a code block is what that code printed. The scripts are in [`code/papers/meta-harness`](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/meta-harness). They run on a laptop with small open models; the paper used large commercial models, and each page says what that changes.

## What you need to know first

You need to know what a language model is and how a prompt works. Some Python helps for Part 6. The [Transformer series](/papers/transformer/) explains the model inside, but this paper treats the model as a black box.
