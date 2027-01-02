---
title: "Taking BERT Apart: Which Piece Matters?"
description: "Section 5.1 of the BERT paper: four models that differ by one change at a time. What next sentence prediction is worth, what two directions are worth, and why a late rescue does not work."
part: 5
covers: "§5, §5.1, Table 5"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

A new soup wins a prize. It has a new spice, better stock and a longer cooking time. Which of them won? You cannot tell from the prize. You must cook it again, each time without one of them.

BERT also changed many things at once: two new training tasks, both directions, more text, larger batches. Section 5 of the paper cooks BERT again without some of them. This page reads the most important test. What is next sentence prediction worth, and what are two directions worth?

## What an ablation study is {§5}

> [!PAPER] · §5
> [![The opening of Section 5, Ablation Studies: in this section, we perform ablation experiments over a number of facets of BERT in order to better understand their relative importance](/img/papers/bert/p5-intro.png)](/img/papers/bert/p5-intro.png)
>
> **What it says:** "we perform ablation experiments over a number of facets of BERT in order to better understand their relative importance." More ablations are in Appendix C.
>
> **What it means:**
>
> A car that wins a race does not tell you which part won it: the engine, the tyres or the driver. To find out, you change one part at a time and race again. That is an ablation.
>
> Section 4 showed that BERT is good. This section asks why. It turns "BERT is good" into "BERT is good *because of* these specific choices". More ablations, about training length and masking, are in Appendix C.

> [!DEFINITION] Ablation study
> An experiment where you remove (or replace) one part of a system, keep everything else the same, and measure how much worse it gets. The word comes from medicine, where ablation means removing tissue. If removing a part costs a lot, that part mattered.

> [!DEFINITION] Dev set (development set)
> A set of labeled examples kept aside from training, used to compare versions of a model and pick settings. Every number of Table 5 is a Dev set score, not an official Test score. Test servers limit submissions: the paper made only one GLUE test submission for each model.

The key rule of a good ablation comes next: change **one** thing at a time.

## Effect of the pre-training tasks {§5.1}

> [!PAPER] · §5.1
> [![Section 5.1: two pre-training objectives evaluated using exactly the same pre-training data, fine-tuning scheme, and hyperparameters as BERT-base. No NSP is a bidirectional model trained with the masked LM but without next sentence prediction. LTR and No NSP is a left-context-only model trained as a standard left-to-right LM, with the left-only constraint also applied at fine-tuning, and no NSP. This is directly comparable to OpenAI GPT, but using a larger training dataset, the BERT input representation and the BERT fine-tuning scheme](/img/papers/bert/p5-setup.png)](/img/papers/bert/p5-setup.png)
>
> **What it says:** two new models are pre-trained "using exactly the same pre-training data, fine-tuning scheme, and hyperparameters as BERT-base". **No NSP** keeps the masked LM but drops next sentence prediction. **LTR & No NSP** is a plain left-to-right language model with no NSP, and the left-only rule is kept during fine-tuning too. That second model "is directly comparable to OpenAI GPT", except for BERT's larger data, input format and fine-tuning recipe.
>
> **What it means:**
>
> Each of these models is a full pre-training run, so each one is expensive. The authors design them as a ladder. Each model differs from the one before by exactly one change, so each change in score can be blamed on that one change.
>
> One detail deserves attention. For **LTR & No NSP**, "the left-only constraint was also applied at fine-tuning, because removing it introduced a pre-train/fine-tune mismatch that degraded downstream performance". You cannot train a model to look only left and then suddenly let it look right. It never learned what to do with that information, and it got worse, not better.
>
> LTR & No NSP is GPT's recipe with BERT's data, input and fine-tuning. [Appendix A.4](bert-why-not-two-one-way-models.md) shows why that matters.

> [!DEFINITION] Hyperparameters
> The settings you choose before training rather than learn: batch size, learning rate, number of steps, dropout rate. "Same hyperparameters" means the only difference between two runs is the one thing being tested.

> [!DEFINITION] LTR and RTL
> **LTR** means left-to-right: a language model that predicts each token from the tokens before it. **RTL** means right-to-left: the same thing reading backwards.

{{FIG:p5_ladder|The four models of Table 5. Each row changes exactly one thing from the row before, so each difference in scores can be blamed on that one change.}}

What differs between the four models is easiest to see in their attention masks and pre-training heads:

{{FIG:p5_four_models|The four models of Table 5, side by side. BERT-base: no mask, MLM and NSP heads. No NSP: no mask, MLM head only. LTR & No NSP: a left-to-right mask (the upper triangle blocked, like GPT), next-word head, and the mask is kept during fine-tuning too. + BiLSTM: the LTR model with a new, randomly initialised BiLSTM added for fine-tuning.}}

### Table 5, row by row

> [!PAPER] · §5.1, Table 5
> [![Table 5 of the BERT paper: Dev set results on MNLI-m, QNLI, MRPC, SST-2 (accuracy) and SQuAD (F1). BERT-base 84.4, 88.4, 86.7, 92.7, 88.5. No NSP 83.9, 84.9, 86.5, 92.6, 87.9. LTR and No NSP 82.1, 84.3, 77.5, 92.1, 77.8. Plus BiLSTM 82.1, 84.1, 75.7, 91.6, 84.9](/img/papers/bert/p5-table5.png)](/img/papers/bert/p5-table5.png)
>
> **What it says:** four rows (BERT-base, No NSP, LTR & No NSP, + BiLSTM) and five tasks. "+ BiLSTM" adds "a randomly initialized BiLSTM on top of the 'LTR + No NSP' model during fine-tuning".
>
> **What it means:**
>
> This table is the main evidence for the paper's central claim: bidirectionality is what makes BERT work. Read it as a ladder, from top to bottom. Each row removes or changes one thing, so the change in score between two rows is the price of that one thing.
>
> The last row is a rescue attempt. It keeps the left-to-right model and adds a BiLSTM on top. It asks whether a little right-side context, added late, can replace real bidirectionality. The differences give the answer.

The five columns are five tasks:

| Column | Task | Score |
|---|---|---|
| MNLI-m | does sentence B follow from A, contradict it, or neither? ("m" = matched: test sentences from the same genres as training) | accuracy |
| QNLI | does this sentence contain the answer to this question? | accuracy |
| MRPC | do these two news sentences mean the same thing? | accuracy |
| SST-2 | is this movie-review sentence positive or negative? | accuracy |
| SQuAD | find the answer span in a paragraph (v1.1) | F1 |

Numbers in a table are easier to compare as differences. Our script `bert_part5.py` subtracts each row from the row before (the Table 5 values are typed in from the paper):

```text
Table 5 (Dev set): change in points
                                                MNLI-m    QNLI    MRPC   SST-2   SQuAD
cost of removing NSP                              -0.5    -3.5    -0.2    -0.1    -0.6
cost of left-to-right instead of MLM              -1.8    -0.6    -9.0    -0.5   -10.1
effect of adding a BiLSTM to the LTR model        +0.0    -0.2    -1.8    -0.5    +7.1
```

{{FIG:p5_table5|Table 5 as a chart (Dev set; the axis starts at 70 so the gaps are visible). Removing NSP mostly hurts QNLI. Switching to left-to-right crashes MRPC and SQuAD. The BiLSTM rescues part of SQuAD but nothing else.}}

**Row 1 to row 2: removing NSP.**

> [!PAPER] · §5.1
> [![We first examine the impact brought by the NSP task. In Table 5, we show that removing NSP hurts performance significantly on QNLI, MNLI, and SQuAD 1.1. The LTR model performs worse than the MLM model on all tasks, with large drops on MRPC and SQuAD](/img/papers/bert/p5-nsp-ltr.png)](/img/papers/bert/p5-nsp-ltr.png)
>
> **What it says:** "removing NSP hurts performance significantly on QNLI, MNLI, and SQuAD 1.1." And comparing No NSP with LTR & No NSP: "The LTR model performs worse than the MLM model on all tasks, with large drops on MRPC and SQuAD."
>
> **What it means:**
>
> The paragraph makes two separate claims, and they rest on different rows. The first compares BERT-base with No NSP: next sentence prediction helps. The second compares No NSP with LTR & No NSP: reading in both directions helps, and it helps a lot.
>
> Keep the two apart, because they do not have the same strength. The differences show that the second claim is much stronger than the first.

Looking at the computed differences, the NSP claim is weaker than the word "significantly" suggests. QNLI really drops (**3.5** points), but MNLI drops **0.5** and SQuAD **0.6**, and MRPC and SST-2 barely move (0.2 and 0.1). The paper does not report how much these Dev scores vary between runs, so we cannot tell how much of a 0.5-point gap is noise. Later work, [RoBERTa](part-6-impact-and-summary.md), questioned whether NSP is needed at all.

> [!NOTE] Why QNLI might care about NSP
> QNLI asks whether a sentence answers a question: a judgement about how two pieces of text relate, which is what NSP practises. That fits the drop, but the paper does not test this explanation directly.

**Row 2 to row 3: one direction instead of two.** This is the big one. All else is equal, and only the direction changes. That costs **9.0** points on MRPC and **10.1** points of F1 on SQuAD, and something on every task. It is the cleanest evidence in the paper that two directions, and not only more data or a bigger batch, explain much of BERT's gain.

> [!PAPER] · §5.1
> [![For SQuAD it is intuitively clear that a LTR model will perform poorly at token predictions, since the token-level hidden states have no right-side context. In order to make a good faith attempt at strengthening the LTR system, we added a randomly initialized BiLSTM on top](/img/papers/bert/p5-bilstm.png)](/img/papers/bert/p5-bilstm.png)
> [![The paragraph ends at the top of the next column: results are still far worse than those of the pre-trained bidirectional models. The BiLSTM hurts performance on the GLUE tasks](/img/papers/bert/p5-bilstm2.png)](/img/papers/bert/p5-bilstm2.png)
>
> **What it says:** an LTR model does badly on SQuAD "since the token-level hidden states have no right-side context". As "a good faith attempt" to help it, they add "a randomly initialized BiLSTM on top". It "does significantly improve results on SQuAD", but they stay "far worse" than the bidirectional models, and "the BiLSTM hurts performance on the GLUE tasks".
>
> **What it means:**
>
> A reader might object: "just add some right context on top of the left-to-right model". The authors try exactly that, in "good faith". The BiLSTM reads the finished vectors in both directions, so each token gets some right-side context at the end.
>
> It is like asking a student who read a text only forwards to look back once at the end. That helps on SQuAD, where the end of an answer depends on the words after it. But it is not the same as reading both ways in every layer, and on GLUE it even hurts.

Why does SQuAD suffer most? SQuAD needs a start and an end position for the answer. Whether a word is the *end* of an answer depends heavily on the words after it. In an LTR model, the vector for each token was built without ever seeing those words.

The BiLSTM adds right-side context, which is why SQuAD jumps by **7.1** points (77.8 to 84.9). But it is one small layer trained only on the task data, while BERT mixes both sides in all 12 layers during pre-training. The result is still **3.6** points below BERT-base (84.9 versus 88.5).

{{FIG:p5_ltr_squad|What the vector of the answer's first word can see. Question "who painted it?", passage "the mona lisa was painted by leonardo da vinci". In a left-to-right model, "leonardo" sees only what came before it; "da vinci" is hidden, so its vector cannot say where the answer ends. In BERT it sees both sides, in every layer.}}

On the GLUE tasks the BiLSTM does not help at all (MNLI unchanged, the others down by 0.2 to 1.8 points). A possible reason, not tested in the paper: this layer starts from random numbers and must learn from a small data set. MRPC has only 3,600 training pairs (§5.2).

> [!DEFINITION] BiLSTM
> A bidirectional LSTM: two LSTMs over the same sequence, one left to right and one right to left, with their outputs joined at each position. The same idea as ELMo, but here trained from zero during fine-tuning.

> [!TIP] Try it yourself
> On SQuAD, how many points does BERT-base lose if it gives up both next sentence prediction and the second direction? How much of that loss comes from each?

<details><summary>The answer</summary>

The loss is $$88.5 - 77.8 = 10.7$$ points. Next sentence prediction takes $$0.6$$ of it and the direction $$10.1$$. So about 94% of the loss comes from reading in one direction only.

</details>

> [!TAKEAWAYS] Key takeaways
> - An **ablation** removes one piece, keeps the rest equal, and measures the loss.
> - **Two directions matter most.** Without them, MRPC loses 9.0 points and SQuAD 10.1.
> - **Next sentence prediction** is worth 3.5 points on QNLI, but only 0.1 to 0.6 on the other four tasks.
> - A small layer on top that reads both ways wins back 7.1 points on SQuAD. It stays 3.6 points behind BERT, and it does not help on the other tasks.

## Check yourself

<details><summary>Why may only one thing change between two rows?</summary>

If two things change, you cannot know which one caused the difference.

</details>

<details><summary>Why does SQuAD suffer so much from one direction?</summary>

The end of an answer depends on the words after it. A left-to-right vector has never seen them.

</details>

<details><summary>Is a difference of 0.5 points proof that next sentence prediction helps?</summary>

Not by itself. The paper does not say how much these scores vary from run to run.

</details>

One could also train two one-way models and join them, as ELMo does. Next: [why BERT does not](bert-why-not-two-one-way-models.md).

<details>
<summary>Run it yourself</summary>

```bash
pip install torch transformers datasets
python bert_part5.py        # the differences of Table 5, the sizes of Table 6, the perplexity
```

<figure><img src="/img/papers/bert/part5-run.png" alt="Terminal output of bert_part5.py: Table 5 differences, Table 6 parameter counts matching the formula, and the WikiText-2 masked-LM perplexity of 7.36" loading="lazy" /><figcaption>The real output of bert_part5.py.</figcaption></figure>

</details>

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [ELMo](https://arxiv.org/abs/1802.05365) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-why-not-two-one-way-models
title: "Why Not Two One-Way Models? And Is GPT a Fair Rival?"
description: "Three arguments against joining a left-to-right and a right-to-left model, with the cost measured, the layer mix of ELMo by hand, and the four other differences between BERT and GPT."
covers: "§5.1, Appendix A.4"
-->

Two people read the same contract. One starts at the first page, the other at the last. In the evening they staple their notes together. Did the two of them understand as much as one person who could turn the pages freely?

ELMo joined two one-way readers like this. The BERT paper gives three arguments against it. We measure one of them and draw another. Then we turn to a second question of fairness: BERT beat GPT, but it also had more text and larger batches. How do the authors rule these out?

## Why not just do what ELMo does? {§5.1}

> [!PAPER] · §5.1
> [![We recognize that it would also be possible to train separate LTR and RTL models and represent each token as the concatenation of the two models, as ELMo does. However: (a) this is twice as expensive as a single bidirectional model; (b) this is non-intuitive for tasks like QA, since the RTL model would not be able to condition the answer on the question; (c) this it is strictly less powerful than a deep bidirectional model, since it can use both left and right context at every layer](/img/papers/bert/p5-elmo-args.png)](/img/papers/bert/p5-elmo-args.png)
>
> **What it says:** you could train a separate LTR and RTL model and glue their vectors together, "as ELMo does". Three reasons against: (a) "twice as expensive"; (b) "non-intuitive for tasks like QA, since the RTL model would not be able to condition the answer on the question"; (c) "strictly less powerful than a deep bidirectional model, since it can use both left and right context at every layer".
>
> **What it means:**
>
> ELMo already used both directions, so why not just build a bigger ELMo? Here the paper does not run an experiment; it argues instead. The three reasons are cost, question answering and depth.
>
> The key word is "strictly" in reason (c). ELMo is like two people who each read the story in one direction and compare notes only at the end. In BERT, the two directions meet in every layer. So the glued model can do nothing that the deep model cannot also do.

Each argument in turn:

- **(a) Cost.** Two full models to pre-train and to run, instead of one.
- **(b) Question answering.** In BERT's input the question comes first and the paragraph second. A right-to-left model starts at the end, so it reads the paragraph before the question. Its vectors for the paragraph words know nothing about what is asked.
- **(c) Depth.** In ELMo the two directions meet only at the very end. In BERT, every layer mixes both sides, so later layers can build on information that already combines left and right. A small grammar slip in the paper can confuse readers here: in "this it is strictly less powerful ... since **it** can use both left and right context at every layer", the second "it" means the deep bidirectional model, not the concatenation.

{{FIG:p5_rtl_qa|Argument (b), as attention tables. Rows are passage tokens, columns question tokens. A left-to-right model lets passage tokens see the question (it comes first). A right-to-left model blocks all of it: the passage never sees the question. BERT allows everything.}}

Argument (a) is easy to measure. We built an LTR stack and an RTL stack of BERT-base size and timed them against one bidirectional model ([`bert_part5_math.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part5_math.py)):

```text
parameters: one bidirectional model 109,482,240; LTR + RTL = 218,964,480
vector per token: bidirectional (512, 768) ; LTR (512, 768) + RTL (512, 768) -> concat (512, 1536)
time for a batch of 8 x 512 tokens on mps (median of 5): one model 133 ms, LTR + RTL 261 ms -> 1.96x
in a sequence of 6 tokens, which positions can token 3 use (1-based)?
  bidirectional, any layer: [1, 2, 3, 4, 5, 6]
  LTR stack, any layer:     [1, 2, 3]    RTL stack, any layer: [3, 4, 5, 6]
  concatenation: both lists, but only side by side at the very top; no layer ever mixes them
```

Twice the parameters and 1.96 times the time, as the paper says. The last lines show argument (c) on a small scale. In the glued model, no single layer ever combines token 1 with token 6 to build token 3.

{{FIG:p5_elmo_concat|ELMo-style versus BERT, with the measured cost. Left: an LTR stack and an RTL stack, each one-directional, glued at the top into 1,536 numbers per token. Right: one stack where every layer mixes both sides, 768 numbers per token. Glued: 219.0M parameters and 261 ms per batch; bidirectional: 109.5M and 133 ms.}}

How ELMo actually combines its layers, in its own paper:

> [!PAPER] Peters et al. (2018a), ELMo · §3.2, Equation (1)
> [![Equation 1 of the ELMo paper: the ELMo vector for token k is gamma task times the sum over layers j of s j task times h k j, a task specific weighting of all biLM layers with softmax-normalized weights s and a scalar gamma](/img/papers/bert/p5-elmo-eq1.png)](/img/papers/bert/p5-elmo-eq1.png)
>
> **What it says:** "we compute a task specific weighting of all biLM layers": $$\text{ELMo}_k = \gamma \sum_{j=0}^{L} s_j\, h_{k,j}$$, where the $$s_j$$ are "softmax-normalized weights" and $$\gamma$$ scales the whole vector.
>
> **What it means:**
>
> Think of a sound mixer with one slider for each layer of ELMo. The task model learns where to set each slider ($$s_j$$) and one master volume ($$\gamma$$). The LSTMs themselves stay frozen.
>
> Here $$h_{k,j}$$ is the vector of token $$k$$ at layer $$j$$, with its forward and backward halves joined. The task model learns only the $$L + 1$$ weights $$s_j$$ and the single number $$\gamma$$.
>
> This "weighted sum" of layers is the idea that Section 5.3 tests on [BERT's layers](bert-frozen-features.md).

**With small numbers.** Let there be two layers, with the vectors $$h_0 = (1, 0)$$ and $$h_1 = (0, 2)$$ for a token. The task model has learned the scores $$0$$ and $$\ln 3$$. The softmax gives $$s_0 = 1/4$$ and $$s_1 = 3/4$$. With $$\gamma = 2$$, the vector is $$2 \times (0.25 \times (1, 0) + 0.75 \times (0, 2)) = (0.5, 3)$$. The second layer counts three times as much as the first, and nothing inside the two layers has changed.

> [!NOTE] An argument, not a measurement
> Point (c) says "strictly less powerful". That is a statement about what the model can represent in principle. The paper gives no experiment comparing BERT with an LTR+RTL concatenation of the same size.

## The other differences between BERT and GPT {§A.4}

Table 5 of the paper has a model called **LTR & No NSP**. It reads from left to right and has no next sentence prediction. It matters for one more reason, which Appendix A.4 explains.

> [!PAPER] · §A.4
> [![Appendix A.4: OpenAI GPT is the most comparable method. Many design decisions in BERT were made to be as close to GPT as possible. Other differences: GPT is trained on the BooksCorpus (800M words), BERT on BooksCorpus and Wikipedia (2,500M words); GPT uses [SEP] and [CLS] only at fine-tuning time, BERT learns them and the sentence A and B embeddings during pre-training; GPT was trained for 1M steps with a batch size of 32,000 words, BERT for 1M steps with 128,000 words; GPT used the same learning rate of 5e-5 for all fine-tuning experiments, BERT chooses a task-specific fine-tuning learning rate](/img/papers/bert/p5-a4.png)](/img/papers/bert/p5-a4.png)
>
> **What it says:** BERT was designed to be as close to GPT as possible, "so that the two methods could be minimally compared". But four other differences remain: training data, when [SEP], [CLS] and the A/B embeddings are learned, batch size, and the fine-tuning learning rate.
>
> **What it means:**
>
> A fair race needs the same track for both runners. BERT was built to be as close to GPT as possible, but four differences remain.
>
> Any of these four could explain part of BERT's advantage over GPT. More data, bigger batches or a tuned learning rate might give a few points on their own. A fair comparison has to rule them out before it gives the credit to bidirectionality.

| | OpenAI GPT | BERT |
|---|---|---|
| Pre-training data | BooksCorpus, 800M words | BooksCorpus 800M + Wikipedia 2,500M words |
| [SEP], [CLS], segment A/B | added only at fine-tuning | learned during pre-training |
| Batch size | 32,000 words, 1M steps | 128,000 words, 1M steps |
| Fine-tuning learning rate | always 5e-5 | best of several, chosen per task on Dev |

> [!PAPER] · §A.4
> [![The opening of Appendix A.4: BERT and OpenAI GPT are fine-tuning approaches, while ELMo is a feature-based approach; many design decisions in BERT were intentionally made to make it as close to GPT as possible; the bi-directionality and the two pre-training tasks account for the majority of the empirical improvements](/img/papers/bert/p5-a4-open.png)](/img/papers/bert/p5-a4-open.png)
>
> **What it says:** design decisions were "intentionally made to make it as close to GPT as possible", and "the bi-directionality and the two pre-training tasks presented in Section 3.1 account for the majority of the empirical improvements".
>
> **What it means:**
>
> This is the paper's thesis in one sentence. BERT and GPT are both fine-tuning approaches, and BERT copied GPT's choices on purpose wherever it could. So the differences that remain are few, and they are the ones that count.
>
> The claim is that two of them, bidirectionality and the two pre-training tasks, give "the majority" of the gain. Section 5.1 is the evidence for it.

{{FIG:p5_gpt_vs_bert|The four non-architecture differences between OpenAI GPT and BERT, as bars and boxes: training text (800M against 3,300M words), batch size (32,000 against 128,000 words per step), when [CLS], [SEP] and A/B are learned, and the fine-tuning learning rate. The "LTR & No NSP" row of Table 5 is GPT's objective with all four BERT advantages.}}

> [!PAPER] · §A.4
> [![To isolate the effect of these differences, we perform ablation experiments in Section 5.1 which demonstrate that the majority of the improvements are in fact coming from the two pre-training tasks and the bidirectionality they enable](/img/papers/bert/p5-a4-end.png)](/img/papers/bert/p5-a4-end.png)
>
> **What it says:** the Section 5.1 ablations show "that the majority of the improvements are in fact coming from the two pre-training tasks and the bidirectionality they enable".
>
> **What it means:**
>
> The logic is a clever control. The LTR & No NSP model is GPT's recipe: left to right, with no NSP. But it is trained with **all four of BERT's advantages**: BERT's data, input format, batch size and fine-tuning.
>
> So any gap between LTR & No NSP and BERT-base cannot come from those four things. It must come from the masked LM, which gives bidirectionality, and from NSP. That gap is large: up to 9.2 points on MRPC (77.5 versus 86.7) and 10.7 on SQuAD (77.8 versus 88.5).

> [!TIP] Try it yourself
> You build the ELMo way with two stacks of BERT-large size. How many parameters is that, and how long is the vector of each token?

<details><summary>The answer</summary>

Two stacks have $$2 \times 335{,}141{,}888 = 670{,}283{,}776$$ parameters. Each gives 1,024 numbers, so the joined vector has 2,048.

</details>

> [!TAKEAWAYS] Key takeaways
> - Two one-way models cost **twice** as much. We measured 261 ms against 133 ms for a batch.
> - The right-to-left model reads the passage before the question, so its passage vectors know nothing of the question.
> - In the joined model, no layer mixes left and right. The paper argues this point and does not test it.
> - BERT differs from GPT in four more ways: text, batch size, when the special tokens are learned, and the fine-tuning rate.
> - The left-to-right model of Table 5 has **all four** of them and still loses 9.2 points on MRPC and 10.7 on SQuAD.

## Check yourself

<details><summary>What does ELMo's <em>γ</em> do?</summary>

It scales the whole mixed vector up or down for the task. The $$s_j$$ decide the mix, and $$\gamma$$ the volume.

</details>

<details><summary>Why is the left-to-right model of Table 5 better than the real GPT for a fair test?</summary>

It was trained with BERT's text, batches, input format and fine-tuning. So only the training tasks and the direction differ.

</details>

The idea is tested. What about plain size? Next: [does a larger BERT help a small task?](bert-does-size-help.md)

The timing comes from [`bert_part5_math.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part5_math.py).

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [ELMo](https://arxiv.org/abs/1802.05365) · [OpenAI GPT](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-does-size-help
title: "Does a Larger BERT Help a Small Task?"
description: "Table 6 of the BERT paper: six sizes from 45.7 to 335.1 million parameters, how to count them, what perplexity means by hand and on real text, and why a large model can help with 3,600 examples."
covers: "§5.2, Table 6"
-->

You have 3,600 pairs of sentences with labels. Will you train a model with 45 million weights or with 335 million? With so few examples, a large model can learn them by heart. Many people in 2018 would have taken the small one.

The paper trained six sizes of BERT and measured each on three tasks. This page reads that table, counts the weights that the paper does not print, and explains the one new column: perplexity.

## Effect of model size {§5.2}

> [!PAPER] · §5.2
> [![Section 5.2: we trained BERT models with a differing number of layers, hidden units and attention heads, otherwise using the same hyperparameters and training procedure. Table 6 reports the average Dev Set accuracy from 5 random restarts of fine-tuning. Larger models lead to a strict accuracy improvement across all four datasets, even for MRPC which only has 3,600 labeled training examples](/img/papers/bert/p5-size-intro.png)](/img/papers/bert/p5-size-intro.png)
>
> **What it says:** several BERT models with different numbers of layers, hidden sizes and heads, all trained the same way. Table 6 reports "the average Dev Set accuracy from 5 random restarts of fine-tuning". "Larger models lead to a strict accuracy improvement", "even for MRPC which only has 3,600 labeled training examples".
>
> **What it means:**
>
> In 2018, many people expected a huge model to overfit a tiny dataset. Think of a student who memorises the answers to 3,600 practice questions and then fails the real exam. That is overfitting.
>
> Here bigger was better even on MRPC, the smallest task. The average over 5 restarts matters: small datasets give noisy scores, and the average makes the trend easier to trust.

> [!DEFINITION] Random restarts
> Fine-tuning the same pre-trained model several times with different random choices. These are the order of the examples and the starting values of the new layer. Results vary a little between restarts, so averaging 5 of them gives a steadier number.

> [!DEFINITION] Overfitting
> When a model memorises its training examples instead of learning the general pattern, so it does well on training data but badly on new data. Big models with few examples are the classic risk.

A small inconsistency: the text says "all four datasets", but Table 6 shows three tasks (MNLI-m, MRPC, SST-2). The paper does not say what the fourth one is.

The three tasks are short to explain. **MNLI-m** asks if one sentence follows from another, contradicts it, or neither. **MRPC** asks if two sentences mean the same. **SST-2** asks if a sentence from a film review is positive or negative.

> [!PAPER] · §5.2, Table 6
> [![Table 6: ablation over BERT model size. Columns: number of layers, hidden size, number of attention heads, masked LM perplexity of held-out training data, and Dev accuracy on MNLI-m, MRPC and SST-2. Rows: 3, 768, 12, 5.84, 77.9, 79.8, 88.4. 6, 768, 3, 5.24, 80.6, 82.2, 90.7. 6, 768, 12, 4.68, 81.9, 84.8, 91.3. 12, 768, 12, 3.99, 84.4, 86.7, 92.9. 12, 1024, 16, 3.54, 85.7, 86.9, 93.3. 24, 1024, 16, 3.23, 86.6, 87.8, 93.7](/img/papers/bert/p5-table6.png)](/img/papers/bert/p5-table6.png)
>
> **What it says:** six model sizes. For each: #L (layers), #H (hidden size), #A (attention heads), "LM (ppl)", "the masked LM perplexity of held-out training data", and Dev accuracy on three tasks.
>
> **What it means:**
>
> Read the table from top to bottom: the models grow in layers, width or heads. Every column improves as you go down. Perplexity falls, and all three accuracies rise.
>
> The fourth row (12, 768, 12) is BERT-base and the last (24, 1024, 16) is BERT-large. The perplexity column measures how well each model fills in the blanks; we explain it next.

L is the number of layers, H the hidden size and A the number of heads. The new column is perplexity.

> [!DEFINITION] Perplexity (ppl)
> A measure of how surprised a language model is by real text. A perplexity of 4 means the model is, on average, as unsure as if it were choosing between 4 equally likely words. Lower is better; a perfect model would have perplexity 1.

For a masked LM, the perplexity is computed over the positions the model has to predict:

$$
\text{ppl} = \exp\!\left( -\frac{1}{N} \sum_{i=1}^{N} \log p(x_i \mid \text{context}) \right)
$$

where:

- $$N$$ is the number of predicted (masked) positions;
- $$x_i$$ is the true token at the $$i$$-th predicted position;
- $$p(x_i \mid \text{context})$$ is the probability the model gave to that true token, from its softmax over the vocabulary;
- $$\log$$ is the natural logarithm, and the minus sign makes the sum positive: the inside of the bracket is the average **cross-entropy** loss;
- $$\exp$$ ("e to the power of") undoes the logarithm, and turns an average loss into "equally likely choices".

So BERT-base's 3.99 means: on text held out from the training data, it is about as unsure as a choice between 4 words. That is the average over the masked tokens.

### How many parameters is each row?

Where the per-layer term $$12H^2 + 13H$$ comes from, piece by piece (all for one layer with hidden size $$H$$ and feed-forward size $$4H$$):

| Part | Matrices | Biases and LayerNorms | Count |
|---|---|---|---|
| Q, K, V, O projections | $$4 \times H \times H$$ | $$4H$$ | $$4H^2 + 4H$$ |
| Feed-forward | $$H \times 4H + 4H \times H$$ | $$4H + H$$ | $$8H^2 + 5H$$ |
| Two LayerNorms | | $$2 \times 2H$$ | $$4H$$ |
| **One layer** | | | $$12H^2 + 13H$$ |

For $$H = 768$$: $$12 \times 768^2 + 13 \times 768 = 7{,}077{,}888 + 9{,}984 = 7{,}087{,}872$$ parameters per layer.

{{FIG:p5_params_terms|Where the parameters of each Table 6 model live. Blue: embeddings (23.8M or 31.8M, fixed by H, not by L). Orange: attention. Green: feed-forward. The embedding tables do not grow with L, so in the 3-layer model they are half of everything.}}

The paper gives parameter counts only for BERT-base and BERT-large. We built every model of Table 6 with the Hugging Face `BertConfig`: 30,522 tokens, 512 positions and a feed-forward size of 4H. PyTorch's `meta` device creates only the shapes and needs no memory. Then we counted:

```python
import torch
from transformers import BertConfig, BertModel

for L, H, A in [(3, 768, 12), (6, 768, 3), (6, 768, 12), (12, 768, 12), (12, 1024, 16), (24, 1024, 16)]:
    cfg = BertConfig(vocab_size=30522, hidden_size=H, num_hidden_layers=L, num_attention_heads=A,
                     intermediate_size=4 * H, max_position_embeddings=512, type_vocab_size=2)
    with torch.device("meta"):              # shapes only, no memory
        model = BertModel(cfg)
    print(L, H, A, sum(p.numel() for p in model.parameters()))
```

```text
 #L    #H  #A        params       formula  embeddings   ppl  MNLI-m  MRPC  SST-2
  3   768  12    45,691,392    45,691,392  23,837,184  5.84    77.9  79.8   88.4
  6   768   3    66,955,008    66,955,008  23,837,184  5.24    80.6  82.2   90.7
  6   768  12    66,955,008    66,955,008  23,837,184  4.68    81.9  84.8   91.3
 12   768  12   109,482,240   109,482,240  23,837,184  3.99    84.4  86.7   92.9
 12  1024  16   183,987,200   183,987,200  31,782,912  3.54    85.7  86.9   93.3
 24  1024  16   335,141,888   335,141,888  31,782,912  3.23    86.6  87.8   93.7
```

The "formula" column is the count by hand (embeddings, plus $$12H^2 + 13H$$ per layer, plus the $$H \times H$$ pooler). It matches the real model in every row. Three things stand out:

- **BERT-base is 109.5M** and **BERT-large is 335.1M** parameters, counted this way. The paper rounds them to "110M" and "340M". ([Inside one layer](bert-inside-one-layer.md#where-110-million-comes-from) discusses the 340M.)
- **The two 6-layer models have exactly the same number of parameters** (66,955,008). Yet 12 heads beat 3 heads on all three tasks: 81.9 against 80.6 on MNLI-m. The number of heads only changes how the same $$H \times H$$ matrices are split up, not how many numbers they hold.
- **The embeddings are a big share of small models.** In the 3-layer model, 23.8M of its 45.7M parameters (52%) are embeddings: the tables for tokens, positions and segments, with their LayerNorm.

{{FIG:p5_size|Table 6 as a chart. Accuracy rises with every step up in size, for all three tasks, including MRPC with its few thousand training examples. Parameter counts are our measurements; everything else is from the paper.}}

### Was this big for 2018?

The two comparison models, in their own papers:

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · Table 3
> [![Table 3 of Attention Is All You Need: variations on the Transformer, with the big model row highlighted: N 6, d model 1024, d ff 4096, h 16, and 213 million parameters](/img/papers/bert/p5-vaswani-table3.png)](/img/papers/bert/p5-vaswani-table3.png)
>
> **What it says:** the "big" Transformer has $$N = 6$$ layers, $$d_{\text{model}} = 1024$$, $$d_{ff} = 4096$$, $$h = 16$$ heads, and **213 million** parameters in total (encoder and decoder together).
>
> **What it means:**
>
> This is the "L=6, H=1024, A=16" in the BERT paper. The "big" Transformer was built for translation, so it has an encoder and a decoder.
>
> The BERT paper counts only the encoder side, "100M parameters for the encoder". That is roughly its share of the 213M in total.

> [!PAPER] Al-Rfou et al. (2018), Character-Level Language Modeling with Deeper Self-Attention · Abstract and Table 1
> [![From the Al-Rfou et al. abstract: a deep 64-layer transformer model with fixed context outperforms RNN variants by a large margin](/img/papers/bert/p5-alrfou-abstract.png)](/img/papers/bert/p5-alrfou-abstract.png)
> [![Table 1 of Al-Rfou et al.: parameters in millions, with the T64 model at 235 million for training and 219 million for inference, bits per character 1.13 on text8](/img/papers/bert/p5-alrfou-table1.png)](/img/papers/bert/p5-alrfou-table1.png)
>
> **What it says:** "a deep (64-layer) transformer model" reaches 1.13 bits per character on text8. Table 1: T64 has **235M** parameters for training (219M at inference; the difference is extra training-only outputs).
>
> **What it means:**
>
> This model reads text one character at a time, not one word at a time, and it is very deep: 64 layers. With 235M parameters, it was the "largest Transformer" that the BERT authors had found.
>
> BERT-large, with 335M parameters by our count, was larger than both models. So the last steps of Table 6 were at the edge of 2018 practice.

Can we check these two numbers with our formula? Only roughly, because both models differ from BERT in their embeddings and outputs:

```text
Vaswani et al. 2017, big encoder: L=6, H=1024: the layers alone, if shaped like BERT's (12H^2 + 13H each) = 75,577,344   (paper says 100M for the encoder)
Al-Rfou et al. 2018: L=64, H=512: the layers alone, if shaped like BERT's (12H^2 + 13H each) = 201,752,576   (paper says 235M)
```

The layers alone give 75.6M and 201.8M. The rest of the published totals is embeddings and other parts. The vocabulary table of the big Transformer, with about 37,000 tokens of 1,024 numbers, adds roughly 38M. So the sizes agree roughly. The exact numbers depend on details that the papers do not state in the same way.

> [!PAPER] · §5.2
> [![For example, the largest Transformer explored in Vaswani et al. (2017) is (L=6, H=1024, A=16) with 100M parameters for the encoder, and the largest Transformer we have found in the literature is (L=64, H=512, A=2) with 235M parameters (Al-Rfou et al., 2018). By contrast, BERT-base contains 110M parameters and BERT-large contains 340M parameters](/img/papers/bert/p5-size-prior.png)](/img/papers/bert/p5-size-prior.png)
>
> **What it says:** the largest Transformer in *Attention Is All You Need* is (L=6, H=1024, A=16) with "100M parameters for the encoder"; the largest they found anywhere is (L=64, H=512, A=2) with 235M (Al-Rfou et al., 2018). BERT-base has 110M and BERT-large 340M.
>
> **What it means:**
>
> This sentence places BERT among the models of its time. Before BERT, a Transformer with a few hundred million parameters was rare. BERT-large was bigger than any Transformer the authors knew of.
>
> Now look at Table 6 again. Much of its gain comes from growing a small model to BERT-base: MNLI-m rises from 77.9 to 84.4. But the gain goes on above that, to 86.6 for BERT-large, at a size that was "already quite large".

> [!PAPER] · §5.2
> [![It has long been known that increasing the model size will lead to continual improvements on large-scale tasks such as machine translation and language modeling. However, we believe that this is the first work to demonstrate convincingly that scaling to extreme model sizes also leads to large improvements on very small scale tasks, provided that the model has been sufficiently pre-trained](/img/papers/bert/p5-size-claim.png)](/img/papers/bert/p5-size-claim.png)
> [![Peters et al. presented mixed results on increasing the pre-trained bi-LM size from two to four layers, and Melamud et al. found 200 to 600 hidden units helped but 1,000 did not. Both used a feature-based approach. We hypothesize that when the model is fine-tuned directly and uses only a very small number of randomly initialized additional parameters, the task-specific models can benefit from the larger, more expressive pre-trained representations even when downstream task data is very small](/img/papers/bert/p5-size-claim2.png)](/img/papers/bert/p5-size-claim2.png)
>
> **What it says:** bigger models were already known to help large tasks like translation. The new claim: "scaling to extreme model sizes also leads to large improvements on very small scale tasks, provided that the model has been sufficiently pre-trained". Earlier feature-based work found mixed results from making models bigger. The authors "hypothesize" the difference is fine-tuning: with only a few new random parameters, even a small task can use a large pre-trained model.
>
> **What it means:**
>
> The new claim is about small tasks. Bigger models were known to help when there is a lot of task data, as in translation. The surprise is that they also help when a task has only a few thousand examples, "provided that the model has been sufficiently pre-trained".
>
> Why did earlier feature-based work see mixed results? The authors "hypothesize" that the answer is fine-tuning. With only a few new random weights, almost everything the task uses was learned in pre-training. So a small task does not have to train a big model from zero.
>
> Note the careful word: the paper offers this explanation but does not test it directly. The measured fact is Table 6 itself. Still, this is the seed of the idea that shaped the following years: pre-train a bigger model, and every task benefits.

### A real perplexity, for scale

First, the definition with a toy you can follow. For $$N$$ predicted words with probabilities $$p_1, \dots, p_N$$ given to the true words:

$$
\text{NLL} = -\frac{1}{N}\sum_{n=1}^{N} \log p_n, \qquad \text{perplexity} = e^{\text{NLL}}
$$

where NLL is the mean negative log-likelihood in **nats** (natural-log units). Sanity check: a model that is uniform over 4 words gives every word $$p = 1/4$$, so NLL $$= \log 4 = 1.386$$ and perplexity $$= 4$$: "as unsure as a 4-way guess".

A real sentence, three masked words, `bert-base-uncased`:

```text
input: she opened the [MASK] with her [MASK] and walked into the [MASK] .
door     p = 0.9586   -log p = 0.0423   (top 3 guesses: door, gate, box)
key      p = 0.1324   -log p = 2.0222   (top 3 guesses: key, hand, keys)
kitchen  p = 0.1823   -log p = 1.7022   (top 3 guesses: room, kitchen, house)
mean NLL = (0.0423 + 2.0222 + 1.7022) / 3 = 1.2556 nats -> perplexity = exp(1.2556) = 3.51
GPT-2 mean NLL = 3.7035 -> perplexity 40.59  (same three words, left context only)
```

{{FIG:p5_ppl|Perplexity in three steps on one sentence. 1: the probability of each true word. 2: the surprise, minus the log of each. 3: average the surprise and raise e to it: 3.51, "about as unsure as a pick among 3.5 equal words".}}

BERT's 3.51 here is close to Table 6's numbers (3.23 to 5.84), but it is one sentence. (GPT-2's 40.59 is not a fair comparison: it predicts each word from the left side only, a harder task.)

What does a masked-LM perplexity of about 4 look like on real text? We measured the released `bert-base-uncased` on the test split of WikiText-2, a public set of Wikipedia articles. The masking follows the paper: 15% of the tokens are chosen, and of those 80% become `[MASK]`, 10% are random and 10% stay. The sequences have 512 tokens, and the random seed is fixed:

```python
chosen = torch.rand(x.shape) < 0.15                    # pick 15% of positions
chosen[:, 0] = chosen[:, -1] = False                   # never [CLS] or [SEP]
r = torch.rand(x.shape)
inp = x.clone()
inp[chosen & (r < 0.8)] = tok.mask_token_id            # 80%: [MASK]
rnd = chosen & (r >= 0.8) & (r < 0.9)                  # 10%: a random token
inp[rnd] = torch.randint(len(tok), x.shape)[rnd]       # the other 10% stay unchanged
logp = torch.log_softmax(model(input_ids=inp).logits[chosen], -1)
nll += -logp.gather(1, x[chosen][:, None]).sum()       # cross-entropy on the chosen positions only
```

```text
WikiText-2 test: 261,428 WordPiece tokens -> 512 sequences of 512 ([CLS] + 510 + [SEP])
predicted positions: 38,984 of 261,120 (14.93%): 31,282 [MASK], 3,947 random, 3,755 unchanged
mean cross-entropy = 1.9967 nats -> masked-LM perplexity = 7.36   (top-1 accuracy 63.6%)
```

So on this text the released model has a perplexity of **7.36**, and its first guess is right **63.6%** of the time. That is higher (worse) than the **3.99** in Table 6. We cannot reproduce the paper's number, and the comparison is not like for like:

- The paper measured "held-out training data": text from the same BooksCorpus and Wikipedia mix BERT was trained on. WikiText-2 is a different sample, with its own formatting (we undid its `@-@` style marks and dropped headings, but other differences remain).
- Table 6's models are the ablation models, trained with the same procedure; the paper does not say the 3.99 was measured on the released checkpoint.
- Our random replacements draw from the whole vocabulary, including rarely used tokens.

The measurement shows two things. The masking recipe works as described: 14.93% of the positions are chosen, split into 80.2%, 10.1% and 9.6%. And a perplexity below 10 on this text is in the same range as the numbers of Table 6.

> [!TIP] Try it yourself
> A model gives the three hidden words the chances $$0.5$$, $$0.25$$ and $$0.125$$. What is its perplexity?

<details><summary>The answer</summary>

The losses are $$0.693$$, $$1.386$$ and $$2.079$$. Their mean is $$1.386$$, and $$e^{1.386} = 4$$. The model was on average as unsure as with 4 equal choices.

</details>

> [!TAKEAWAYS] Key takeaways
> - In Table 6, **every** step up in size improves all three tasks, also MRPC with its 3,600 examples.
> - The six models have 45.7 to 335.1 million parameters by our count. One layer has $$12H^2 + 13H$$.
> - Two models have exactly the same 66,955,008 parameters. The one with 12 heads beats the one with 3.
> - **Perplexity** is $$e$$ to the mean loss: BERT-base has 3.99. We measured 7.36 on other text, so the two cannot be compared directly.
> - The authors' explanation: in fine-tuning, almost nothing starts from random numbers. They did not test it.

## Check yourself

<details><summary>Why do more heads not add parameters?</summary>

The same matrices are cut into more, smaller pieces. With 768 numbers, 3 heads have 256 each and 12 heads have 64 each.

</details>

<details><summary>In the smallest model, half of the weights are embeddings. Why?</summary>

The embedding tables depend on the hidden size, not on the number of layers. With only 3 layers, the rest is small.

</details>

<details><summary>Why are the scores of Table 6 averages over 5 restarts?</summary>

On small data, the order of the examples and the random start change the score. One run can be lucky or unlucky. An average of five is steadier.

</details>

So far, every weight was trained for every task. Next: [what if BERT is frozen?](bert-frozen-features.md)

The counts and the perplexity come from [`bert_part5.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part5.py) and [`bert_part5_math.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part5_math.py).

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [Al-Rfou et al.](https://arxiv.org/abs/1808.04444) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-frozen-features
title: "Frozen BERT: Which Layer Should You Read?"
description: "Section 5.3 of the BERT paper: name tagging with a BERT that never changes. Six ways to read its 13 layers, the tagger shape by shape, and our smaller re-run with three seeds."
covers: "§5.3, Table 7"
-->

You want to try twenty small models on a million documents. If each one fine-tunes BERT, you pay for twenty trainings of BERT. If you run BERT once, save its vectors and train the small models on those, you pay once.

But which vectors? BERT gives 13 for each token: one before the first layer and one after each of its 12 layers. This page reads the paper's test on finding names in news texts. How good is a frozen BERT, and which layer is best?

## Feature-based approach with BERT {§5.3}

There are two ways to reuse a pre-trained model: feature-based (freeze it, use its vectors) and fine-tuning (train everything). Every BERT result up to this point in the paper was fine-tuned. Section 5.3 asks whether frozen BERT features are good too.

> [!PAPER] · §5.3
> [![Section 5.3: all results so far used fine-tuning. However, the feature-based approach, where fixed features are extracted from the pre-trained model, has certain advantages. First, not all tasks can be easily represented by a Transformer encoder architecture. Second, there are major computational benefits to pre-compute an expensive representation of the training data once and then run many experiments with cheaper models on top](/img/papers/bert/p5-feature-why.png)](/img/papers/bert/p5-feature-why.png)
>
> **What it says:** the feature-based approach "has certain advantages". First, "not all tasks can be easily represented by a Transformer encoder architecture". Second, "major computational benefits": compute the expensive BERT vectors once, then run many experiments "with cheaper models on top".
>
> **What it means:**
>
> Think of a cook who makes one big pot of stock on Sunday and uses it for different soups all week. The feature-based approach runs the expensive BERT once and saves its vectors. Many cheaper models then reuse the saved vectors.
>
> The first advantage matters too. Some tasks do not fit the shape "one encoder plus one small layer" and need their own model on top. In practice, frozen features are often what people use: for search indexes, for clustering, or when many small models reuse the same text.

**Use case.** A team wants to try twenty different classifiers on a million documents. Fine-tuning means twenty full BERT training runs. Feature-based means running BERT once over the million documents, saving the vectors, and training twenty small models on the saved vectors, each in minutes.

> [!PAPER] · §5.3
> [![The two approaches are compared on the CoNLL-2003 Named Entity Recognition task. The input uses a case-preserving WordPiece model and includes the maximal document context provided by the data. Following standard practice it is a tagging task, but no CRF layer is used](/img/papers/bert/p5-feature-setup.png)](/img/papers/bert/p5-feature-setup.png)
> [![We use the representation of the first sub-token as the input to the token-level classifier over the NER label set](/img/papers/bert/p5-feature-setup-b.png)](/img/papers/bert/p5-feature-setup-b.png)
> [![To ablate the fine-tuning approach, we apply the feature-based approach by extracting the activations from one or more layers without fine-tuning any parameters of BERT. These contextual embeddings are used as input to a randomly initialized two-layer 768-dimensional BiLSTM before the classification layer](/img/papers/bert/p5-feature-setup2.png)](/img/papers/bert/p5-feature-setup2.png)
>
> **What it says:** the task is CoNLL-2003 named entity recognition. BERT reads text with a "case-preserving WordPiece model" and "the maximal document context". There is no CRF layer, and each word is represented by its **first sub-token**. For the feature-based runs, activations are extracted "without fine-tuning any parameters of BERT" and fed to "a randomly initialized two-layer 768-dimensional BiLSTM".
>
> **What it means:**
>
> These details are what you would need to copy to reproduce the result. Each one is a small, deliberate choice. Names start with capital letters, so the model keeps case. The model also sees the whole document around each sentence, because more context helps to spot a name.
>
> Two more choices keep the comparison simple. There is no CRF, a layer that scores whole sequences of tags, so each word gets its tag on its own. And in the feature-based runs, no weight of BERT changes: only the new BiLSTM and the output layer learn.

> [!DEFINITION] CoNLL-2003
> A standard named entity recognition dataset of English news stories (Reuters), from a 2003 shared task. Every word is tagged as part of a person, organisation, location, miscellaneous name, or none.

> [!DEFINITION] Case-preserving (cased)
> A tokenizer that keeps capital letters, so "Apple" and "apple" are different tokens. The `bert-base-uncased` model lowercases everything. For names, capitals are a strong clue, so NER uses the cased model.

> [!DEFINITION] BiLSTM
> Two LSTMs over the same text, one from left to right and one from right to left. Their outputs are joined for each word. An LSTM is an older kind of network that reads word by word and carries a memory along.

> [!DEFINITION] CRF (conditional random field)
> An output layer often put on top of taggers. It scores whole sequences of tags, so it can learn rules like "I-PER cannot follow B-ORG". BERT leaves it out and predicts every tag on its own.

The tags come from the CoNLL-2003 data format, described in its own paper:

> [!PAPER] Tjong Kim Sang and De Meulder (2003), Introduction to the CoNLL-2003 Shared Task · §2.3
> [![The CoNLL-2003 data format: one word per line with its part-of-speech tag, chunk tag and named entity tag; the I-XXX tag is used for words inside a named entity of type XXX, B-XXX marks the first word of a second entity right after another of the same type, following the IOB scheme of Ramshaw and Marcus 1995](/img/papers/bert/p5-conll-format.png)](/img/papers/bert/p5-conll-format.png)
>
> **What it says:** each line holds a word, its part of speech, its chunk tag and its **named entity tag**. "The I-XXX tag is used for words inside a named entity of type XXX"; when two entities of the same type are next to each other, the first word of the second one gets B-XXX. Four types: persons (PER), organisations (ORG), locations (LOC) and miscellaneous (MISC).
>
> **What it means:**
>
> The tags are a small grammar. "I" means inside a name of a given type, and "B" marks where a new name starts right after another of the same type. So the tags of neighbouring words depend on each other.
>
> That is the kind of rule a CRF can enforce, and BERT's per-token classifier cannot: each word picks its tag alone. Our figure uses the common modern variant, in which every name starts with a B-tag.

{{FIG:p5_bio|A real CoNLL-2003 dev sentence (#99), "Lithuania - Danius Gleveckas ( 13rd )": one tag per word (B-LOC, O, B-PER, I-PER, O, O, O). WordPiece splits "Danius" into Dani ##us and "Gleveckas" into G ##lev ##eck ##as; the tagger reads only the first piece of each word.}}

Why would a CRF help? A per-token classifier picks each tag on its own, and can produce impossible sequences. A toy with hand-made scores for three words (rows) and three tags (columns):

```text
scores (rows = words ['met', 'Ada', 'Lovelace'], columns = ['O', 'B-PER', 'I-PER']): 3.0, 0.5, 0.2; 1.2, 1.0, 0.4; 0.3, 0.6, 2.5
per-token argmax: ['O', 'O', 'I-PER']  (sum 6.7; O followed by I-PER is invalid)
best valid sequence: ['O', 'B-PER', 'I-PER']  (sum 6.5)
```

{{FIG:p5_crf|Left: which tag may follow which (an I-PER cannot follow O). Right: picking the best tag per word gives O O I-PER (score 6.7), which breaks the rule; the best valid sequence is O B-PER I-PER (score 6.5). A CRF finds the best valid sequence; BERT's tagger in Section 5.3 does not use one.}}

> [!DEFINITION] Viterbi decoding
> The algorithm a CRF uses to find the highest-scoring valid tag sequence, by keeping the best partial sequence ending in each tag at each word. It is exact and fast: work proportional to (words) × (tags)².

> [!DEFINITION] First sub-token
> WordPiece can split one word into several pieces: "Danius" becomes `Dani` `##us`. A tagger needs one label per word, so BERT uses only the vector of the first piece and ignores the rest.

> [!DEFINITION] Hidden state (activation)
> The vector a layer outputs for each token. BERT-base has 13 of them per token: the embedding output, then one after each of the 12 layers. "Extracting the activations" means saving some of these vectors.

The six feature choices in Table 7 read different hidden states:

{{FIG:p5_layers|The six feature choices of Table 7. A weighted sum learns one weight per layer and adds the layers up; concatenation glues the last four 768-number vectors into one of 3,072 numbers.}}

> [!PAPER] · §5.3, Table 7
> [![Table 7: CoNLL-2003 NER results. ELMo Dev F1 95.7, Test F1 92.2. CVT Test 92.6. CSE Test 93.1. Fine-tuning: BERT-large Dev 96.6, Test 92.8; BERT-base Dev 96.4, Test 92.4. Feature-based BERT-base, Dev F1: Embeddings 91.0, Second-to-Last Hidden 95.6, Last Hidden 94.9, Weighted Sum Last Four Hidden 95.9, Concat Last Four Hidden 96.1, Weighted Sum All 12 Layers 95.5. Scores are averaged over 5 random restarts](/img/papers/bert/p5-table7.png)](/img/papers/bert/p5-table7.png)
>
> **What it says:** three earlier systems (ELMo, CVT, CSE), BERT fine-tuned, and six feature-based BERT-base variants. Scores are entity-level F1, "averaged over 5 random restarts".
>
> **What it means:**
>
> The table has three blocks: earlier systems, BERT fine-tuned, and frozen BERT-base with six ways to pick its vectors. The question is how close the frozen rows get to the fine-tuned ones.
>
> The scores are entity-level F1: a name counts as found only if its type and its whole span are right. F1 joins two shares: how many of the marked names are right, and how many of the true names were found. Each score is an average over 5 restarts, so small gaps are a little easier to trust than single runs.

> [!PAPER] · §5.3
> [![Results are presented in Table 7. BERT-large performs competitively with state-of-the-art methods. The best performing method concatenates the token representations from the top four hidden layers of the pre-trained Transformer, which is only 0.3 F1 behind fine-tuning the entire model. This demonstrates that BERT is effective for both fine-tuning and feature-based approaches](/img/papers/bert/p5-feature-result.png)](/img/papers/bert/p5-feature-result.png)
>
> **What it says:** BERT-large "performs competitively with state-of-the-art methods". The best feature-based variant, concatenating the top four layers, is "only 0.3 F1 behind fine-tuning the entire model".
>
> **What it means:**
>
> The best frozen choice is "only 0.3 F1 behind fine-tuning the entire model". So you can freeze BERT and lose very little, at least on this task.
>
> That is a practical result. A frozen BERT can run once and serve many small models, as in the use case. Note also the careful word "competitively" for BERT-large; the test scores show why the paper chose it.

Reading Table 7 carefully:

- **Fine-tuning:** BERT-large 96.6 Dev / 92.8 Test, BERT-base 96.4 / 92.4. Note the word "competitively": on the **Test** set, CSE (93.1) is higher than BERT-large (92.8). NER is not one of BERT's eleven new records.
- **Embeddings alone: 91.0.** The embedding output is the word-lookup vector plus position and segment, before any attention. It knows nothing about the sentence. Only the small tagger on top adds some context. BERT's own layers bring 3.9 to 5.1 points more.
- **Last hidden 94.9 is worse than second-to-last 95.6.** One common explanation (not tested in the paper): the last layer is shaped most by the pre-training task of guessing masked words. So the layer before it holds more general information.
- **Combining layers helps:** weighted sum of the last four 95.9, concatenating them **96.1**. Summing all 12 layers (95.5) is worse than using only the top four.
- **96.1 versus 96.4:** the best frozen choice is 0.3 points behind fine-tuned BERT-base on Dev.

{{SCENE:pp_bt_layers|The 13 outputs of the frozen BERT as a stack, and what goes out to the small tagger. Choose a layer and read its F1. The second-to-last layer beats the last one, and the last four together are best.}}

> [!DEFINITION] Weighted sum of layers
> Multiply each layer's vector by a learned number (its weight) and add them up. The result has the same size as one layer (768 numbers). ELMo combined its layers this way. In code: `(softmax(w)[:, None] * layers).sum(0)`.

The frozen-feature tagger of Section 5.3, shape by shape, on "Ada Lovelace met Charles Babbage in London .":

```text
WordPiece tokens               [13]
all hidden states              [13, 13, 768]
first sub-token of each word   [8, 13, 768]
concat last four layers        [8, 3072]
BiLSTM output                  [8, 768]
tag scores                     [8, 9]
BiLSTM layer 1 (input 3072): 2 directions x 4 x (384*3072 + 384*384 + 2*384) = 10,622,976
BiLSTM layer 2 (input 768):  2 directions x 4 x (384*768 + 384*384 + 2*384)  = 3,545,088
classifier 9 x 768 + 9 = 6,921;  tagger total 14,174,985 trainable, BERT-base-cased frozen (108,310,272 parameters never change)
```

The LSTM count: each direction has four blocks, three gates and the new content. Each block has a matrix from the input (3,072 numbers) and one from its own last state (384 numbers). PyTorch adds two bias vectors. That gives $$4 \times (384 \times 3072 + 384 \times 384 + 2 \times 384)$$ per direction.

{{FIG:p5_tagger|The Section 5.3 tagger, shape by shape. BERT's 13 hidden states (n × 13 × 768, frozen) → concatenate the last four (n × 3,072) → a 2-layer BiLSTM with 768 outputs (14.17M weights, trained) → a linear layer to 9 tags (6,921 weights) → softmax per word.}}

## A smaller re-run of the feature-based experiment

Can we see the same pattern ourselves? We ran a smaller version of the experiment in `bert_part5_ner.py`:

- **Model:** `bert-base-cased`, frozen (no weight of BERT changes).
- **Data:** CoNLL-2003 from the Hugging Face hub (`eriktks/conll2003`). Training: the first **5,000** of the 14,041 training sentences. Evaluation: the whole Dev set, **3,250** sentences (51,362 words). Each sentence is read on its own: this copy of the dataset has no document boundaries, so there is no "maximal document context".
- **Features:** all 13 hidden states, first sub-token of every word, saved once.
- **Classifier:** a 2-layer BiLSTM with 384 units per direction (768 in total, our reading of "768-dimensional"), then a linear layer over the 9 tags; Adam, learning rate 0.001, batch 32, 4 epochs. Each choice trained with **3 seeds**, averaged (the paper used 5).
- **Score:** entity-level F1 on Dev, computed by our own code (an entity counts as correct only if its type and its exact span match).

The heart of the feature extraction:

```python
enc = tok(words, is_split_into_words=True, return_tensors="pt")
with torch.no_grad():                                                  # BERT is frozen
    hs = torch.stack(bert(**enc, output_hidden_states=True).hidden_states, 2)[0]   # (tokens, 13, 768)
wid = enc.word_ids(0)                                                  # which word each token belongs to
first = [t for t, w in enumerate(wid) if w is not None and (t == 0 or wid[t - 1] != w)]
features = hs[first]                                                   # (words, 13, 768): first sub-token only

concat_last_four = features[:, 9:13].flatten(1)                        # (words, 3072)
weighted_last_four = (torch.softmax(w, 0)[None, :, None] * features[:, 9:13]).sum(1)   # w: 4 learned weights
```

The results:

```text
CoNLL-2003: 5000 training sentences used, 3250 dev sentences; labels: ['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC', 'B-MISC', 'I-MISC']
features: 67634 train words, 51362 dev words, 13 layers x 768 numbers each, 34 s
Embeddings                   dev F1 = 82.66   (seeds: 82.73, 82.42, 82.82; 113 s)
Second-to-last hidden        dev F1 = 89.94   (seeds: 88.72, 90.25, 90.84; 127 s)
Last hidden                  dev F1 = 88.64   (seeds: 88.13, 89.03, 88.77; 161 s)
Weighted sum last four       dev F1 = 90.37   (seeds: 90.08, 90.00, 91.05; 311 s)
Concat last four             dev F1 = 91.17   (seeds: 90.94, 91.41, 91.16; 484 s)
Weighted sum all 12 layers   dev F1 = 90.49   (seeds: 91.28, 89.60, 90.59; 450 s)
```

{{FIG:p5_ner|Dev F1 for each feature choice: the paper's Table 7 and our smaller re-run. The absolute numbers are lower in our run (fewer training sentences, no document context, a smaller training budget), but the shape agrees.}}

Lined up against Table 7:

| Feature choice | Paper, Dev F1 (Table 7) | Our re-run, Dev F1 |
|---|---|---|
| Embeddings | 91.0 | 82.66 |
| Second-to-last hidden | 95.6 | 89.94 |
| Last hidden | 94.9 | 88.64 |
| Weighted sum last four | 95.9 | 90.37 |
| Concat last four | **96.1** | **91.17** |
| Weighted sum all 12 layers | 95.5 | 90.49 |

What agrees with the paper:

- **The embeddings alone are clearly worst** (82.66), about 6 to 8.5 points below every choice that uses BERT's layers. BERT's layers add much more context than the small BiLSTM can add alone.
- **Concatenating the last four layers is best** (91.17), in both the paper and our run.
- **The second-to-last layer beats the last layer** (89.94 versus 88.64), as in the paper (95.6 versus 94.9).
- **Combining the top four layers beats any single layer**, whether summed or concatenated.

One thing does not agree. In our run, the weighted sum of all 12 layers (90.49) is a little better than the weighted sum of the last four (90.37). The paper has the opposite order. But the gap is only 0.12 points, and the three seeds of the 12-layer choice range from 89.60 to 91.28. So our run cannot separate the two.

Our absolute numbers are about 5 to 8.3 points lower than the paper's. That is expected. We trained on 5,000 of the 14,041 sentences, for 4 epochs, and without a search for the best settings. We also lack the document context of the paper. And we did not fine-tune BERT, so this run says nothing about the 96.4 of fine-tuning.

> [!TIP] Try it yourself
> You freeze BERT-large and lay its last four layers side by side. How long is the vector of each word? How many weights has a single linear layer from there to 9 tags, with bias?

<details><summary>The answer</summary>

BERT-large has 1,024 numbers for each layer, so $$4 \times 1{,}024 = 4{,}096$$. The layer has $$9 \times 4{,}096 + 9 = 36{,}873$$ weights.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Feature-based** means: run BERT once, save its vectors, and train a small model on them. BERT does not change.
> - The last four layers side by side give **96.1** F1. Fine-tuning gives 96.4.
> - The second-to-last layer (95.6) beats the last one (94.9). Embeddings alone have only 91.0.
> - Our smaller run has lower numbers, 82.66 to 91.17, but the best and the worst choice are the same.
> - BERT set no record here: another system had 93.1 on the test set, and BERT-large 92.8.

## Check yourself

<details><summary>Why do the embeddings alone do so badly?</summary>

They are looked up before any attention. They know the word and its place, and nothing about the sentence around it.

</details>

<details><summary>Why may the last layer be worse than the one before it?</summary>

A common explanation: the last layer is shaped most by the task of guessing hidden words. The paper does not test this.

</details>

<details><summary>What can a CRF do that the tagger of this section cannot?</summary>

It scores whole sequences of tags. So it can forbid an I-PER that follows an O.

</details>

One question is left: was the long training needed, and was 80/10/10 a good rule? [Two last tests](bert-longer-training-other-masks.md).

<details>
<summary>Run it yourself</summary>

```bash
pip install torch transformers datasets
python bert_part5_ner.py    # the frozen features, about 28 minutes on an Apple M5 Pro
```

<figure><img src="/img/papers/bert/part5-ner-run.png" alt="Terminal output of bert_part5_ner.py: dataset sizes, feature extraction, and Dev F1 for six frozen-feature choices, each averaged over three seeds" loading="lazy" /><figcaption>The real output of bert_part5_ner.py.</figcaption></figure>

</details>

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [CoNLL-2003](https://arxiv.org/abs/cs/0306050) · [ELMo](https://arxiv.org/abs/1802.05365) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-longer-training-other-masks
title: "Longer Training, Other Masks"
description: "The last two tests of the BERT paper: how accuracy grows over a million steps for a masked and a left-to-right model, and what six masking recipes do to fine-tuned and to frozen BERT."
covers: "Appendices C.1 and C.2, Figure 5, Table 8"
-->

A left-to-right model gets a lesson from every word. BERT gets one from 15% of the words. So in the same time, BERT does less than a sixth of the exercises. Should it not learn more slowly?

And the strange 80/10/10 rule: would "always hide the word" have been as good? The two last tests of the paper answer these questions. They stand in the appendix, but they decide how one trains such a model.

## How long to pre-train {§C.1}

Two tasks appear on this page. **MNLI** asks if one sentence follows from another, contradicts it, or neither. **NER** (named entity recognition) marks the names of people, places and organisations in a text.

Appendix C has two tests. The first asks whether BERT's long pre-training is necessary.

> [!PAPER] · §C.1
> [![Appendix C.1: Figure 5 presents MNLI Dev accuracy after fine-tuning from a checkpoint pre-trained for k steps. Question 1: does BERT really need such a large amount of pre-training (128,000 words per batch times 1,000,000 steps)? Answer: yes, BERT-base achieves almost 1.0% additional accuracy on MNLI when trained on 1M steps compared to 500k steps. Question 2: does MLM pre-training converge slower than LTR pre-training, since only 15% of words are predicted in each batch? Answer: the MLM model does converge slightly slower than the LTR model. However, in terms of absolute accuracy the MLM model begins to outperform the LTR model almost immediately](/img/papers/bert/p5-c1.png)](/img/papers/bert/p5-c1.png)
>
> **What it says:** two questions. Does BERT need all that pre-training? "Yes": "almost 1.0% additional accuracy on MNLI" at 1M steps compared to 500k. Does the masked LM learn more slowly, since it only predicts 15% of the words? It does "converge slightly slower", but "begins to outperform the LTR model almost immediately".
>
> **What it means:**
>
> The masked LM looks wasteful. In each sentence, only 15% of the words get a prediction, so 85% give no training signal of their own. A left-to-right model learns from every word.
>
> So two worries are natural: does BERT need such long training, and does it learn more slowly? The answer to both is yes, with an important addition: the masked LM "begins to outperform the LTR model almost immediately". And the long training pays: from 500k to 1M steps, MNLI rises by almost 1 point.

> [!DEFINITION] Checkpoint
> A saved copy of a model's weights at some point during training. Fine-tuning from the checkpoint at step k shows how good the model was after k steps of pre-training.

> [!DEFINITION] Converge
> To settle: a training run converges when more steps no longer change it much. "Converges slower" means it needs more steps to reach its best.

The total pre-training in Question 1 is the paper's own product: 128,000 words per batch × 1,000,000 steps = **128 billion** words. (The paper rounds 256 × 512 = 131,072 to 128,000.)

> [!PAPER] · §C.1, Figure 5
> [![Figure 5: MNLI Dev accuracy after fine-tuning, starting from model parameters pre-trained for k steps, for k from near 0 to 1,000 thousand. Two curves: BERT-base with the masked LM, rising to about 84, and BERT-base left-to-right, flattening near 82](/img/papers/bert/p5-figure5.png)](/img/papers/bert/p5-figure5.png)
>
> **What it says:** two curves, BERT-base with the masked LM and BERT-base trained left to right, measured at several checkpoints.
>
> **What it means:**
>
> The x-axis is k, the pre-training steps in thousands, and the y-axis is MNLI dev accuracy after fine-tuning. Each point is a separate fine-tuning run, started from the checkpoint saved after k steps.
>
> The figure shows both answers at once. The MLM curve is still rising at 1M steps, and it runs over the LTR curve almost the whole way.

How to read it:

- **Both curves rise**, then flatten. More pre-training always helped, but with smaller gains later on.
- **The MLM curve is still climbing between 500k and 1M steps**: that is the "almost 1.0%" of Question 1.
- **At the first checkpoint the left-to-right model is ahead**, which fits "converges slightly slower". It gets a training signal from every word, the MLM from only 15%. But the MLM curve passes it before step 100,000. By the end, the gap is about 2 points. We read this from the figure, as the paper prints no number.

The trade-off is worth it. The MLM sees fewer training signals per batch, but each one uses context from both sides.

How many predictions does each objective get from one batch?

```text
one batch = 256 x 512 = 131,072 tokens; masked LM predicts 15% = 19,661; left-to-right LM predicts every next token, about 131,072
over 1,000,000 steps: 19,661,000,000 masked-LM predictions versus about 131,072,000,000 for LTR (6.67x more)
```

These totals assume 512 tokens at every step. In fact, 90% of the steps used 128 tokens, so the true totals are smaller. The ratio of 6.67 does not depend on this.

{{FIG:p5_signal|Training signal per batch. The masked LM predicts 15% of tokens (19,661 per batch); a left-to-right LM predicts almost every token (about 131,072). The masked LM gets 6.67 times fewer training signals, yet Figure 5 shows it overtakes the left-to-right model almost at once.}}

That is the "converges slightly slower" of Question 2, made concrete: per step the masked LM learns from 6.67 times fewer predictions. Figure 5 shows it is still the better choice.

## Masking strategies {§C.2}

BERT chooses 15% of the tokens. Of these, 80% become `[MASK]`, 10% a random token, and 10% stay. [The 80/10/10 rule](bert-the-80-10-10-rule.md) explains why. Appendix C.2 tests whether it was a good choice.

> [!PAPER] · §C.2
> [![Appendix C.2: In Section 3.1, we mention that BERT uses a mixed strategy for masking the target tokens when pre-training with the masked language model objective. The following is an ablation study to evaluate the effect of different masking strategies](/img/papers/bert/p5-c2.png)](/img/papers/bert/p5-c2.png)
> [![Note that the purpose of the masking strategies is to reduce the mismatch between pre-training and fine-tuning, as the [MASK] symbol never appears during the fine-tuning stage. We report the Dev results for both MNLI and NER. For NER, we report both fine-tuning and feature-based approaches, as we expect the mismatch will be amplified for the feature-based approach as the model will not have the chance to adjust the representations](/img/papers/bert/p5-c2-why.png)](/img/papers/bert/p5-c2-why.png)
>
> **What it says:** the mixed strategy exists "to reduce the mismatch between pre-training and fine-tuning, as the [MASK] symbol never appears during the fine-tuning stage". They test MNLI and NER, and for NER also the feature-based approach, because "the mismatch will be amplified for the feature-based approach as the model will not have the chance to adjust the representations".
>
> **What it means:**
>
> The main paper only argues for the 80/10/10 recipe. Here it is tested.
>
> Why would the mismatch be worse for frozen features? With fine-tuning, every weight of BERT is adjusted on the task's real sentences, so the model can unlearn any habit tied to `[MASK]`. With frozen features, BERT is used exactly as pre-trained.
>
> Suppose its vectors for ordinary, unmasked words are not very informative, because it was never asked to predict an unmasked word. Then nothing can fix that afterwards. So the feature-based NER column is the most sensitive test of the recipe.

> [!DEFINITION] Pre-train / fine-tune mismatch
> A difference between what the model sees during pre-training and what it sees later. During pre-training, inputs contain `[MASK]` tokens; real sentences in a task never do. A model that learned to do its "real work" only at `[MASK]` positions might handle normal text less well.

> [!PAPER] · §C.2, Table 8
> [![Table 8: ablation over different masking strategies. Masking rates MASK, SAME, RND and Dev set results MNLI fine-tune, NER fine-tune, NER feature-based. 80, 10, 10: 84.2, 95.4, 94.9. 100, 0, 0: 84.3, 94.9, 94.0. 80, 0, 20: 84.1, 95.2, 94.6. 80, 20, 0: 84.4, 95.2, 94.7. 0, 20, 80: 83.7, 94.8, 94.6. 0, 0, 100: 83.6, 94.9, 94.6](/img/papers/bert/p5-table8.png)](/img/papers/bert/p5-table8.png)
> [![The results are presented in Table 8. MASK means that we replace the target token with the [MASK] symbol for MLM; SAME means that we keep the target token as is; RND means that we replace the target token with another random token. The left part of the table shows the probabilities used during MLM pre-training (BERT uses 80%, 10%, 10%). For the feature-based approach, we concatenate the last 4 layers of BERT as the features](/img/papers/bert/p5-c2-legend.png)](/img/papers/bert/p5-c2-legend.png)
>
> **What it says:** for the 15% of tokens chosen for prediction, MASK = replace with `[MASK]`, SAME = keep the token, RND = replace with a random token. Each row is a different split. "BERT uses 80%, 10%, 10%." The feature-based column uses the concatenation of the last four layers, the winner of the [test on layers](bert-frozen-features.md).
>
> **What it means:**
>
> Read each row as a recipe for the 15% of tokens chosen for prediction. It says how many become `[MASK]`, how many stay the same, and how many become a random token. BERT's own recipe is the first row.
>
> Each recipe is measured in three ways: MNLI fine-tuned, NER fine-tuned, and NER with frozen features. Six recipes and three measurements give 18 numbers.

{{FIG:p5_table8|Table 8 as a picture. Each bar shows what happens to the tokens chosen for prediction. In each results column, the best value is drawn in the accent colour and the worst in red.}}

Row by row:

1. **80 / 10 / 10 (BERT's recipe):** 84.2, 95.4, 94.9. The best NER scores in both columns.
2. **100 / 0 / 0 (always `[MASK]`):** MNLI is fine with 84.3. But feature-based NER drops to **94.0**, the worst value in that column and 0.9 below BERT's recipe. This is the predicted mismatch. The model only ever had to predict at `[MASK]`, and its frozen vectors for normal words are less useful.
3. **80 / 0 / 20:** 84.1, 95.2, 94.6. Random replacement without any "keep" cases.
4. **80 / 20 / 0:** 84.4, 95.2, 94.7. Interestingly the best MNLI score in the table, 0.2 above BERT's recipe.
5. **0 / 20 / 80 (no `[MASK]` at all):** 83.7, 94.8, 94.6.
6. **0 / 0 / 100 (always random):** **83.6** on MNLI, the worst. Here the model is trained to find and fix wrong words, and 15% of every training input is noise.

> [!PAPER] · §C.2
> [![From the table it can be seen that fine-tuning is surprisingly robust to different masking strategies. However, as expected, using only the MASK strategy was problematic when applying the feature-based approach to NER. Interestingly, using only the RND strategy performs much worse than our strategy as well](/img/papers/bert/p5-c2-result.png)](/img/papers/bert/p5-c2-result.png)
>
> **What it says:** "fine-tuning is surprisingly robust to different masking strategies." But "using only the MASK strategy was problematic when applying the feature-based approach to NER", and "using only the RND strategy performs much worse than our strategy as well".
>
> **What it means:**
>
> The 80/10/10 recipe is a safe middle ground. Its main value is to protect frozen-feature use: always `[MASK]` gives the worst score there. Always a random token gives the worst MNLI score.
>
> "Surprisingly robust" is an honest phrase. The authors seem to have expected the recipe to matter more when they fine-tune, and it did not. The differences are small.

Putting numbers on "robust": across all six recipes, MNLI moves within **0.8** points (83.6 to 84.4) and fine-tuned NER within **0.6** (94.8 to 95.4). Feature-based NER moves within **0.9** (94.0 to 94.9), with always-`[MASK]` at the bottom. These are small differences between single numbers without error bars. So the masking recipe matters little when you fine-tune, and a bit more when you freeze.

One more detail, which the paper does not explain: BERT's own row here has 84.2 on MNLI, but BERT-base in Table 5 has 84.4. They are probably different training runs. The paper does not say.

> [!TIP] Try it yourself
> After how many steps has a left-to-right model made as many predictions as the masked model makes in 1,000,000 steps?

<details><summary>The answer</summary>

The masked model predicts 15% of the tokens, so $$0.15 \times 1{,}000{,}000 = 150{,}000$$ steps are enough. If only the number of predictions counted, BERT would be far behind. In Figure 5 it is ahead almost from the start.

</details>

> [!TAKEAWAYS] Key takeaways
> - From 500,000 to 1,000,000 steps, MNLI still rises by almost 1.0 point.
> - The masked model gets 6.67 times fewer predictions, and still overtakes the left-to-right model almost at once.
> - For **fine-tuning**, the masking recipe hardly matters: MNLI stays within 0.8 points over six recipes.
> - For **frozen** features, always `[MASK]` is the worst: 94.0 against 94.9 for 80/10/10.
> - These are single numbers without error bars, so small gaps prove little.

## Check yourself

<details><summary>Why is a frozen BERT more sensitive to the masking recipe?</summary>

Fine-tuning can repair vectors that fit only `[MASK]`. A frozen model stays as it was trained.

</details>

<details><summary>Which recipe has the best MNLI score?</summary>

80% `[MASK]` and 20% unchanged, with 84.4. BERT's own recipe has 84.2. The gap is too small to call a winner.

</details>

The paper has now answered its own questions. Next: [what did others find when they asked again?](part-6-impact-and-summary.md)

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)
