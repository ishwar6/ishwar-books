---
title: "A Mathematical Framework for Transformer Circuits"
short: Circuits
description: "The 2021 paper that started reverse-engineering transformers by hand. It writes a small attention-only model as a sum of simple pieces you can read straight from the weights: bigram tables, skip-trigrams and induction heads. Every equation is derived step by step, next to the paper's own figures and real code on small open models."
authors: [Nelson Elhage, Neel Nanda, Catherine Olsson, Tom Henighan, Nicholas Joseph, Ben Mann, Amanda Askell, Yuntao Bai, Anna Chen, Tom Conerly, Nova DasSarma, Dawn Drain, Deep Ganguli, Zac Hatfield-Dodds, Danny Hernandez, Andy Jones, Jackson Kernion, Liane Lovitt, Kamal Ndousse, Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish, Chris Olah]
org: Anthropic
year: 2021
venue: Transformer Circuits Thread
url: https://transformer-circuits.pub/2021/framework/index.html
accent: "#a77bf3"
date: 2026-10-12
parts: 7
tags: [interpretability, mechanistic-interpretability, transformers, circuits, attention]
learn:
  - "What mechanistic interpretability is, and why the paper compares it to reverse-engineering a compiled program"
  - "Why the paper studies tiny attention-only models, and what dropping MLPs, biases and layer norm costs"
  - "The whole model in four equations, with every symbol, every shape and a worked example by hand"
  - "The residual stream as a shared channel: every layer reads with a linear map and writes by adding"
  - "Virtual weights, subspaces and the bandwidth problem, with real numbers from small open models"
  - "Why a zero-layer transformer can only learn bigrams, derived step by step, and the bigram table read straight from real weights"
  - "How one attention head splits into a QK circuit and an OV circuit, and how two heads compose into an induction head"
  - "What the paper could not read, and how superposition, sparse autoencoders and circuit tracing went on from there"
---

## Why this paper

Large language models work, but nobody wrote down the rules they follow. The rules are hidden inside millions or billions of learned numbers. In December 2021 a team at Anthropic published a long web article that asked: can we read those rules out of the numbers, the way a programmer reads a compiled program back into source code?

They started small. They took transformers with zero, one and two layers, kept only the attention part, and showed that each model can be written as a **sum of simple pieces**. Each piece can be read directly from the weights, without running the model. A zero-layer model is a table of word pairs (bigrams). A one-layer model adds "skip-trigrams" and a simple kind of copying. A two-layer model builds **induction heads**, a small circuit that lets a model continue a pattern it has seen earlier in the text. Induction heads became one of the best-known findings in interpretability.

The paper also gave the field its vocabulary: the **residual stream**, **virtual weights**, the **QK circuit** and the **OV circuit**, **path expansion**. Much later work on reading the inside of language models uses these words. The paper is long and dense, so this series reads it slowly and derives every equation by hand.

**Short on time?** [The whole paper on one page](circuits-the-whole-paper-on-one-page.md) tells it all in about 15 minutes.

## How the parts are organised

Each page answers one question and takes 7 to 15 minutes. Read them in this order:

1. **The big idea and the residual stream**
   - 1.1 **[Reading Rules from the Weights](part-1-the-residual-stream.md)**: why a model is like a program without its source code, and what the paper leaves out to keep it simple.
   - 1.2 **[The Model in Four Equations](circuits-the-model-in-four-equations.md)**: from a token to the scores of the next one, with every sign and shape.
   - 1.3 **[The Stream Is a Sum](circuits-the-stream-is-a-sum.md)**: layers only add, so you can ask who made a prediction.
   - 1.4 **[Virtual Weights and Bandwidth](circuits-virtual-weights-and-bandwidth.md)**: how layers that never touch still talk, and why the stream is crowded.
   - 1.5 **[Zero Layers](circuits-zero-layers-a-table-of-word-pairs.md)**: the smallest model is a table of word pairs.
2. **One attention head, taken apart**
   - 2.1 **[Many Heads, One Sum](part-2-one-attention-head.md)**: why you can study one head at a time.
   - 2.2 **[A Head Moves Information](circuits-a-head-moves-information.md)**: read, mix, write, and the tensor product that says it in one line.
   - 2.3 **[Two Matrices Are the Whole Head](circuits-two-matrices-are-the-whole-head.md)**: $${W_{\mathrm{Q}}}^{\top} W_{\mathrm{K}}$$ and $$W_{\mathrm{O}} W_{\mathrm{V}}$$, and why queries, keys and values are not the point.
   - 2.4 **[The QK and OV Circuits in Words](circuits-qk-and-ov-read-as-words.md)**: what a real head looks for, and what it says.
3. **Paths through the model**
   - 3.1 **[Multiply the Model Out](part-3-paths-through-the-model.md)**: the path expansion trick.
   - 3.2 **[The Paths of a Real Model](circuits-the-paths-of-a-real-model.md)**: every share of one real score.
   - 3.3 **[Freeze the Attention](circuits-freeze-the-attention.md)**: the step that makes the rest linear.
4. **One-layer models**
   - 4.1 **[Three Words Make a Rule](part-4-one-layer-models.md)**: skip-trigrams, read from the weights.
   - 4.2 **[Heads That Copy](circuits-heads-that-copy.md)**: what most heads do with their rules.
   - 4.3 **[Built-in Bugs](circuits-skip-trigram-bugs.md)**: why "keep in bay" goes up together with "keep in mind".
   - 4.4 **[Eigenvalues Find Copying](circuits-eigenvalues-find-copying.md)**: one number that says whether a head copies.
   - 4.5 **[What the Copy Score Says](circuits-what-the-copy-score-says.md)**: the result for every head, and where the number misleads.
5. **Two-layer models**
   - 5.1 **[What a Second Layer Adds](part-5-two-layer-models.md)**: three kinds of composition, and the 81 paths.
   - 5.2 **[Attention Scores as Paths](circuits-attention-scores-as-paths.md)**: how the same word can get two different scores.
   - 5.3 **[Which Heads Talk to Each Other?](circuits-which-heads-talk.md)**: the composition diagram, and the bug in it.
   - 5.4 **[Which Paths Do the Work?](circuits-which-terms-matter.md)**: term importance and virtual attention heads.
6. **Induction heads**
   - 6.1 **[Say What Came Next Last Time](part-6-induction-heads.md)**: what an induction head does.
   - 6.2 **[Pure Nonsense, Twice](circuits-random-tokens-test.md)**: the hardest test, and the two heads that pass it.
   - 6.3 **[How Two Heads Find the Next Word](circuits-how-two-heads-do-it.md)**: the note, the shift and the equation.
   - 6.4 **[Is the Story True?](circuits-prove-it-from-the-weights.md)**: proof from the weights, and switching heads off.
7. **After the paper**
   - 7.1 **[The Two Thirds It Could Not Read](part-7-after-the-paper.md)**: MLP layers and their neurons.
   - 7.2 **[Induction in Large Models](circuits-induction-in-large-models.md)**: from a toy to real language models.
   - 7.3 **[Superposition](circuits-superposition.md)**: why one neuron means several things.
   - 7.4 **[Sparse Autoencoders](circuits-sparse-autoencoders.md)**: how to get the hidden features out.
   - 7.5 **[Circuit Tracing](circuits-circuit-tracing.md)**: following one answer through a large model.

## How to read the boxes

- A **teal "From the paper" box** shows the exact words of the paper as a highlighted screenshot (click it to open it full size), followed by **what it says**, the main words of the paper, and **what it means**, an explanation of those lines and of what the authors mean but do not write.
- A **yellow definition box** explains a technical word the first time it appears. If you already know the word, skip the box.
- The small tag above a heading names the section of the paper you are reading, so you can follow along on the paper's web page.
- A **green "Key takeaways" box** near the end of every page says what to remember. Short questions with hidden answers follow it.

Code blocks show real code, and the output under them is what that code printed. The scripts are in [`code/papers/circuits`](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits). They use the open-source TransformerLens library and small public models, and they run on the CPU of an Apple M5 Pro (64 GB). Most need less than a minute, and the longest about ten.

## What you need to know first

You need to know what a vector and a matrix are, and how to multiply a matrix by a vector. Everything else is explained when it first appears. It helps to know roughly what a transformer is and what attention does; the [attention series](/writings/attention-1-self-attention/) explains both from zero. The first five pages need almost none of it. Attention itself is opened up [after that](part-2-one-attention-head.md).
