---
title: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
short: BERT
description: "The 2018 paper that taught one model to read text in both directions at once, then reuse that skill for almost any language task. Explained step by step in short pages, with the paper's own text, pictures and real code."
authors: [Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova]
org: Google AI Language
year: 2018
venue: NAACL 2019
arxiv: "1810.04805"
code: https://github.com/google-research/bert
date: 2026-10-04
tags: [bert, transformers, nlp, pre-training]
learn:
  - "How the field got to BERT: n-grams, word2vec, RNNs, attention, the Transformer, ELMo and GPT, each with its equation"
  - "Why reading in both directions matters, and why older models could not do it"
  - "How BERT turns text into numbers: WordPiece tokens, [CLS], [SEP], segment and position embeddings"
  - "The two pre-training tasks, masked language modelling and next sentence prediction, run on the real model"
  - "How one pre-trained model is fine-tuned for classification, question answering and more"
  - "What the ablation studies show, and what later work (RoBERTa, ALBERT, DistilBERT, ELECTRA) changed"
---

## Why this paper

For a long time, a model that understood language had to be built again for almost every task. In 2018, GPT showed a simpler way: train one model on plain text, then adapt it to each task with one small layer. But GPT read from left to right only.

BERT kept the recipe and changed the exercise. It fills in hidden words, so it can learn from both sides at once. It set new best results on eleven tasks, and about a year later Google wrote that it was using BERT to understand searches. Many ideas of modern language models (pre-training, fine-tuning, masked words, `[CLS]` vectors) are easy to understand here, because one short paper uses them all.

The paper is short, but dense. This breakdown reads it slowly, in its own order, and checks its claims with real code on the model the authors released.

## How the six parts are organised

**Short on time?** [The whole paper on one page](bert-the-whole-paper-on-one-page.md) tells it all in about 14 minutes.

Each part follows the paper's own sections. Each page takes 5 to 15 minutes and answers one question. Read them in this order:

1. **The big idea**, in six short pages:
   - 1.1 **[What BERT Is](part-1-the-big-idea.md)**: the title and the Abstract. Pre-train once, then adapt a copy to each task.
   - 1.2 **[Why One Direction Is Not Enough](bert-why-one-direction-is-not-enough.md)**: §1. The chain rule, and GPT-2 and BERT on the same blanks.
   - 1.3 **[One Mask Apart](bert-one-mask-apart.md)**: §1, Figure 3. What separates BERT from GPT and from ELMo.
   - 1.4 **[Fill in the Blanks](bert-fill-in-the-blanks.md)**: §1. The fix, its loss, and the three promises of the paper.
   - 1.5 **[Word and Sentence Vectors](bert-word-and-sentence-vectors.md)**: §2.1. What models learned from plain text before BERT.
   - 1.6 **[Context and Fine-tuning](bert-elmo-and-fine-tuning.md)**: §2.1 to §2.3. ELMo, GPT and ImageNet, and "bank" in four sentences.
2. **The model and its input**, in four short pages:
   - 2.1 **[One Stack, Two Sizes](part-2-architecture-and-input.md)**: §3, Figure 1. Layers, width and heads.
   - 2.2 **[Inside One Layer, by Hand](bert-inside-one-layer.md)**: §3, Appendix A.2. Attention, GELU, and a count of all 109,482,240 weights.
   - 2.3 **[How Text Becomes Tokens](bert-how-text-becomes-tokens.md)**: §3. WordPiece, `[CLS]` and `[SEP]`.
   - 2.4 **[Three Vectors In, One Vector Out](bert-three-vectors-in-one-out.md)**: §3, Figure 2. Token, segment and position, added.
3. **Pre-training**, in four short pages:
   - 3.1 **[Hide the Words You Predict](part-3-pre-training.md)**: §3.1. How a two-way model cheats, and the masked language model.
   - 3.2 **[The 80/10/10 Rule](bert-the-80-10-10-rule.md)**: §3.1, Appendix A.1. Why a chosen word is not always hidden.
   - 3.3 **[Next Sentence Prediction](bert-next-sentence-prediction.md)**: §3.1. Does text B really follow text A?
   - 3.4 **[The Training Run](bert-the-training-run.md)**: §3.1, Appendix A.2. The data, a million steps, and one sum of two losses.
4. **Fine-tuning and results**, in five short pages:
   - 4.1 **[One Model, Many Tasks](part-4-fine-tuning-and-results.md)**: §3.2, Figure 4. How a task plugs into BERT.
   - 4.2 **[The GLUE Exam](bert-the-glue-exam.md)**: §4.1, Appendices A.3 and B.1. Nine tasks and one new matrix.
   - 4.3 **[Reading the GLUE Table](bert-reading-the-glue-table.md)**: §4.1, Table 1. The results, and our own training on two tasks.
   - 4.4 **[Finding the Answer Span](bert-finding-the-answer-span.md)**: §4.2, Table 2. An answer is a start and an end.
   - 4.5 **[No Answer, and Multiple Choice](bert-no-answer-and-multiple-choice.md)**: §4.3 and §4.4, Tables 3 and 4. SQuAD v2.0 and SWAG.
5. **Taking BERT apart**, in five short pages:
   - 5.1 **[Which Piece Matters?](part-5-ablations.md)**: §5.1, Table 5. Without the second task, and with one direction only.
   - 5.2 **[Why Not Two One-Way Models?](bert-why-not-two-one-way-models.md)**: §5.1, Appendix A.4. The cost of two readers, and a fair look at GPT.
   - 5.3 **[Does a Larger BERT Help a Small Task?](bert-does-size-help.md)**: §5.2, Table 6. Six sizes, and perplexity by hand.
   - 5.4 **[Frozen BERT](bert-frozen-features.md)**: §5.3, Table 7. Which layer should you read?
   - 5.5 **[Longer Training, Other Masks](bert-longer-training-other-masks.md)**: Appendices C.1 and C.2, Table 8.
6. **After BERT**, in four short pages:
   - 6.1 **[Better Training and Smaller Models](part-6-impact-and-summary.md)**: §6, RoBERTa, SpanBERT, ALBERT and DistilBERT.
   - 6.2 **[Today's Encoders](bert-todays-encoders.md)**: XLNet, ELECTRA, DeBERTa, Sentence-BERT and ModernBERT.
   - 6.3 **[What BERT Cannot Do](bert-what-it-cannot-do.md)**: seven limits, measured.
   - 6.4 **[The Series in Review](bert-the-series-in-review.md)**: two drawings, the key numbers, the words, and six questions.

**Background (optional)**, in five short pages. Read them before Part 1 for the road to BERT, or after Part 6 for the road from it:

- **[Before BERT](background-before-and-after-bert.md)**: counting words, word vectors, and networks with a memory.
- **[From Attention to Pre-training](bert-from-attention-to-pre-training.md)**: how attention replaced memory, and the three models of 2018.
- **[The Curve Since 2018](bert-the-curve-since-2018.md)**: how fast the scores rose, and what size brings.
- **[The Modern Encoders](bert-the-modern-encoders.md)**: ModernBERT, NeoBERT and mmBERT, and a fair test against decoders.
- **[Blanks That Write](bert-blanks-that-write.md)**: how a fill-in model can write a text.

## How to read the boxes

- A **teal "From the paper" box** shows the exact lines of the paper as a highlighted screenshot. Click the screenshot to see it at full size. Under it, **What it says** gives the main words of the paper. **What it means** then explains those lines, and what the authors mean but do not write. When the box shows a different paper, the box gives the name of that paper.
- The small **Paper §3.1** tag above a heading tells you which section of the paper you are reading, so you can follow along in the PDF.
- A **yellow definition box** explains a technical word. If you know the word, skip the box.
- A **green "Key takeaways" box** ends every page with what to remember. After it come some questions with hidden answers.

Code blocks show real code, and the output shown under them is what that code actually printed. The scripts are in [`code/papers/bert`](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert).

## What you need to know first

Nothing. Every term is explained when it first appears. BERT is built on **attention**, the mechanism that lets each word look at the other words; the paper only needs the idea, but if you want to see how attention works inside, the [attention series](/writings/attention-1-self-attention/) explains it from zero.
