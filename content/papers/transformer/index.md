---
title: "Attention Is All You Need"
short: Transformer
description: "The 2017 paper that replaced recurrence with attention and gave us the Transformer, the design behind most large language models today. Short pages in seven parts, with the paper's own text, worked equations, the whole model written from scratch in Python, and real code on a released translation model."
authors: [Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin]
org: Google Brain, Google Research, University of Toronto
year: 2017
venue: NeurIPS 2017
arxiv: "1706.03762"
code: https://github.com/tensorflow/tensor2tensor
accent: "#e0a458"
date: 2026-10-18
parts: 7
tags: [transformer, attention, machine-translation, deep-learning, nlp]
learn:
  - "Why recurrent networks were slow to train, and how attention removes the step-by-step loop"
  - "The encoder and the decoder, with every shape of the base model"
  - "Scaled dot-product attention and multi-head attention, worked by hand and on real weights"
  - "Why the paper divides by the square root of the key size, and what the mask in the decoder does"
  - "Sine and cosine position encodings, and why they let the model read word order"
  - "The training recipe: the learning-rate warm-up, dropout and label smoothing"
  - "What the results and the model variations show, and what the paper started"
  - "How to write the whole Transformer yourself in Python, check it against a released model, and train a small one"
---

## Why this paper

Before 2017, the best translation systems read a sentence one word at a time. Each step waited for the step before it, so training could not use the full power of a GPU. This paper removed that loop. Its model, the **Transformer**, lets every word look at every other word in one step, through a mechanism called **attention**.

The Transformer translated better than the systems before it and trained in a fraction of the time. The same design now runs most large language models, and many image and speech models.

## The pages, in reading order

**Short on time?** [The whole paper on one page](tr-the-whole-paper-on-one-page.md) tells it all in about 17 minutes.

Every other page takes 15 minutes or less and answers one question. You can read the pages in order, or start with the one you need.

**Background: before the paper** (optional)

- [Recurrent Networks: Reading One Word at a Time](background-the-road-to-the-transformer.md): how a network read one word at a time, why it forgot, and how the LSTM helped.
- [One Network Reads, One Network Writes](tr-encoder-decoder-and-the-bottleneck.md): one network reads, one writes, and everything passes through one vector.
- [Attention: Look Back at Every Word](tr-the-first-attention.md): look back at every source word, worked by hand and in code.
- [The Price of One Step at a Time](tr-the-price-of-one-step-at-a-time.md): why training still took days.

**Part 1. The Big Idea** (title, abstract, §1 and §2)

- 1.1 [The Big Idea: Attention Is All You Need](part-1-the-big-idea.md): the claim, line by line, and a released model that translates one sentence.
- 1.2 [Why Reading One Word at a Time Is Slow](tr-one-word-at-a-time.md): the chain of a recurrent layer against the table of attention, with times.
- 1.3 [Train on All Words at Once, Write Word by Word](tr-teacher-forcing-and-writing.md): why training is parallel and writing is not.
- 1.4 [The Models That Came Closest](tr-the-models-that-came-closest.md): the convolutional models, and how many layers two words need to meet.

**Part 2. The Architecture** (§3, §3.1, §3.3 to §3.5, Figure 1)

- 2.1 [The Architecture: Two Halves and Six Layers](part-2-the-architecture.md): the two stacks and every shape on the way.
- 2.2 [Add and Norm: How a Deep Stack Stays Healthy](tr-residual-connections-and-layer-norm.md): the small rule around every block.
- 2.3 [The Small Network and the Big Table](tr-feed-forward-and-embeddings.md): the network for each token, and one table with three jobs.
- 2.4 [Word Order from Sines and Cosines](tr-word-order-from-sines.md): the sine and cosine waves, and why a shift is a rotation.
- 2.5 [A Whole Encoder from Our Own Pieces](tr-an-encoder-layer-checked.md): our own layer against a released model, and what breaks it.

**Part 3. Attention** (§3.2, Figure 2)

- 3.1 [Attention: The Equation, Step by Step](part-3-attention.md): Equation 1 with every matrix printed.
- 3.2 [Why Divide by the Square Root?](tr-why-divide-by-the-square-root.md): how large scores slow the learning.
- 3.3 [Multi-Head Attention: Eight Ways to Read at Once](tr-multi-head-attention.md): eight heads, from the equation to the code.
- 3.4 [Who Asks Whom: Three Uses and One Mask](tr-three-uses-of-attention.md): who may look where, and the mask.
- 3.5 [Three Silent Bugs in Attention Code](tr-three-silent-attention-bugs.md): three mistakes that give no error.

**Part 4. Why Self-Attention** (§4, Table 1)

- 4.1 [Why Self-Attention? The Work](part-4-why-self-attention.md): the three questions and the work of a layer.
- 4.2 [Waiting Steps and the Path Between Two Words](tr-waiting-steps-and-paths.md): who must wait, and how far a signal travels.
- 4.3 [Long Texts, Small Windows and Convolutions](tr-long-texts-and-convolutions.md): windows, filters, and the limits.

**Part 5. Training** (§5)

- 5.1 [Training: The Data and the Hardware](part-5-training.md): sentence pairs, batches, and 12 hours on 8 GPUs.
- 5.2 [Adam and the Warm-Up: How Far to Move](tr-adam-and-warm-up.md): the optimizer and the learning rate of Equation 3.
- 5.3 [Dropout and Label Smoothing: Do Not Be Too Sure](tr-dropout-and-label-smoothing.md): two guards against a model that is too sure.
- 5.4 [One Training Step, from Batch to Update](tr-one-training-step.md): the seven moves, on a tiny model that learns to reverse lists.

**Part 6. Results and Impact** (§6, §7, Tables 2 to 4, appendix)

- 6.1 [Results: How Well and at What Price?](part-6-results-and-impact.md): BLEU by hand, the main table, and the cost.
- 6.2 [From Scores to Sentences: Averaging and Beam Search](tr-beam-search-and-averaging.md): how a sentence is chosen.
- 6.3 [What Matters in the Design: One Change at a Time](tr-what-matters-in-the-design.md): the ablations, and a count of the weights.
- 6.4 [A Second Task, the Conclusion and What Came Next](tr-parsing-and-what-came-next.md): grammar trees, the conclusion, and the models that followed.
- 6.5 [Inside the Heads: What Do They Look At?](tr-inside-the-heads.md): the attention pictures of the appendix, repeated on a released model.

**Part 7. Build It from Scratch** (the whole model in code)

- 7.1 [Build It from Scratch: The Parts](part-7-build-it-from-scratch.md): embeddings, positions, attention and masks, each checked against PyTorch.
- 7.2 [From Blocks to the Whole Model](tr-layers-and-the-whole-model.md): layers, stacks, and the number of weights.
- 7.3 [Real Weights in Our Own Code](tr-load-a-released-model.md): real weights in our own code.
- 7.4 [Train Your Own Small Transformer](tr-train-a-small-transformer.md): a model that learns to rewrite dates in four minutes.

## How to read the boxes

- A **teal "From the paper" box** shows the exact lines of the paper as a highlighted screenshot. Click the screenshot to see it at full size. Under it, **What it says** gives the main words of the paper. **What it means** then explains those lines, and what the authors mean but do not write. When the box shows a different paper, the box gives the name of that paper.
- A **yellow definition box** explains a technical word the first time it occurs. If you know the word, skip the box.
- The small **Paper §3** tag above a heading tells you which section of the paper you read.
- A **green "Key takeaways" box** ends each page with the facts to remember.

Code blocks show real code, and the output under a code block is what that code printed. The scripts are in [`code/papers/transformer`](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer).

## What you need to know first

You need to know what a vector and a matrix are, and how to multiply them. Every other term is explained when it first occurs. The [attention series](/writings/attention-1-self-attention/) explains self-attention from zero, and is a good companion to [the pages on attention](part-3-attention.md).
