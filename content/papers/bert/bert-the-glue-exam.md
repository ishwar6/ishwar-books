---
title: "The GLUE Exam and the Layer That Takes It"
description: "The nine GLUE tasks with examples, the fine-tuning settings, and the one new matrix W: its loss by hand, on a toy vector, on a real model and checked in code."
part: 4.2
covers: "§4, §4.1, Appendices A.3 and B.1"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

"A gorgeous, witty film." Positive or negative? "How do I learn Python?" and "What is the best way to learn Python?": the same question or not? Such small tests, nine of them, form an exam for language models. It is called GLUE.

BERT takes all of them with one body and one small new matrix for each test. This page meets the nine tests, lists the settings, and follows the new matrix $$W$$ from the formula to real numbers. What does it compute, and how large is it?

## Section 4: the experiments {§4}

> [!PAPER] · §4 and §4.1
> [![The start of Section 4, Experiments: fine-tuning results on 11 NLP tasks. Section 4.1 GLUE: the General Language Understanding Evaluation benchmark is a collection of diverse natural language understanding tasks](/img/papers/bert/p4-glue-intro.png)](/img/papers/bert/p4-glue-intro.png)
>
> **What it says:** this section presents "BERT fine-tuning results on 11 NLP tasks". The first group is GLUE, "a collection of diverse natural language understanding tasks", described in Appendix B.1.
>
> **What it means:**
>
> Eleven tasks sounds like a lot, so count them. The eight GLUE tasks of Table 1 make eight. SQuAD v1.1, SQuAD v2.0 and SWAG make three more.
>
> Between them, the tasks use three of the four shapes of Figure 4: pairs of texts, single texts and question answering. The fourth shape, tagging every word, comes in Section 5.3, with the [frozen features](bert-frozen-features.md).

> [!DEFINITION] GLUE
> The General Language Understanding Evaluation benchmark (Wang et al., 2018): nine English tasks about single sentences or pairs of sentences, with one public leaderboard. A model's GLUE score is the average over the tasks.

## The nine GLUE tasks {§B.1}

First, the benchmark's own summary table:

> [!PAPER] Wang et al. (2018), GLUE · §3, Table 1
> [![Table 1 of the GLUE paper: the nine tasks grouped as single-sentence, similarity and paraphrase, and inference tasks, with training and test sizes, task type, metric and domain; CoLA uses Matthews correlation and MNLI matched and mismatched accuracy](/img/papers/bert/p4-x-glue-table1.png)](/img/papers/bert/p4-x-glue-table1.png)
>
> **What it says:** nine tasks in three groups: single-sentence (CoLA, SST-2), similarity and paraphrase (MRPC, STS-B, QQP), and inference (MNLI, QNLI, RTE, WNLI). The **Metrics** column says how each is scored: CoLA by **Matthews correlation**, STS-B by Pearson/Spearman correlation, MNLI by accuracy on a **matched** and a **mismatched** test set.
>
> **What it means:**
>
> A benchmark is like a school exam with several subjects. Each subject has its own marking rule, and this table lists the rules. You need them to read BERT's Table 1.
>
> Two rules matter most. MNLI is tested twice, on text like the training data and on text from new genres, so it gets two numbers, "m/mm". CoLA is marked with the Matthews correlation, so its column is not really an accuracy.

> [!DEFINITION] Matthews correlation
> A score for yes/no classification between -1 and +1 that stays fair when one answer is much more common than the other. 0 means "no better than guessing", 1 means perfect. GLUE uses it for CoLA, where most sentences are grammatical.

> [!DEFINITION] Matched and mismatched
> MNLI's two test sets. **Matched** examples come from the same kinds of text (genres) as the training data; **mismatched** examples come from genres the model never trained on. A model that scores well on both generalises.

Before the results, let us meet the tasks. Appendix B.1 describes each one.

> [!PAPER] · §B.1
> [![Appendix B.1: GLUE results come from the GLUE leaderboard and the OpenAI blog. MNLI: given a pair of sentences, predict entailment, contradiction or neutral. QQP: are two Quora questions semantically equivalent. QNLI: a version of SQuAD converted to binary classification, does the sentence contain the answer to the question](/img/papers/bert/p4-b1a.png)](/img/papers/bert/p4-b1a.png)
> [![Appendix B.1 continued: SST-2, binary sentiment of movie review sentences. CoLA, is an English sentence linguistically acceptable. STS-B, sentence pairs scored 1 to 5 for similarity. MRPC, are two news sentences semantically equivalent](/img/papers/bert/p4-b1b.png)](/img/papers/bert/p4-b1b.png)
> [![Appendix B.1 continued: RTE, binary entailment like MNLI with much less training data. WNLI, a small inference dataset with construction issues; every submitted system performed worse than the 65.1 majority-class baseline, so it is excluded to be fair to OpenAI GPT](/img/papers/bert/p4-b1c.png)](/img/papers/bert/p4-b1c.png)
>
> **What it says:** one paragraph per dataset. For WNLI, "every trained system that's been submitted to GLUE has performed worse than the 65.1 baseline accuracy of predicting the majority class. We therefore exclude this set to be fair to OpenAI GPT." For the GLUE submission they "always predicted the majority class".
>
> **What it means:**
>
> You cannot read Table 1 without knowing what each column measures. A score of 70 means very different things on a task with two answers and on a task with three. Our table gives each task in one line, with a made-up example.
>
> The WNLI note is honest and a little strange. In 2018, no submitted system beat the score of always giving the most common label, 65.1. So the paper leaves WNLI out of its average, and for the server it always gave the majority class.

Here are all nine, with one made-up example each:

| Task | Input | Question the model answers | Example |
|---|---|---|---|
| **MNLI** | premise + hypothesis | entailment, contradiction or neutral? | "A man plays guitar." / "A person makes music." → entailment |
| **QQP** | two Quora questions | do they ask the same thing? | "How do I learn Python?" / "What is the best way to learn Python?" → same |
| **QNLI** | question + one sentence | does the sentence contain the answer? | "Where was Ada born?" / "Ada was born in London." → yes |
| **SST-2** | one movie-review sentence | positive or negative? | "A gorgeous, witty film." → positive |
| **CoLA** | one sentence | is it acceptable English? | "The more you read, the more you learn." → yes; "Read more you the." → no |
| **STS-B** | two sentences | how similar are they, from 1 to 5? | "A dog runs." / "A puppy is running." → about 4.5 |
| **MRPC** | two news sentences | do they mean the same? | → yes or no |
| **RTE** | premise + hypothesis | does the first imply the second? | like MNLI, two classes, small data |
| **WNLI** | two sentences with a pronoun | (left out by the paper) | |

> [!DEFINITION] Binary classification
> A task with exactly two possible answers, like positive or negative, yes or no.

> [!DEFINITION] Majority-class baseline
> The score you get by always answering with the most common label, without reading the input. On WNLI that already gives 65.1% accuracy, and in 2018 no submitted model beat it, so the paper leaves WNLI out of its average.

## The classification layer {§4.1}

> [!PAPER] · §4.1
> [![Section 4.1: to fine-tune on GLUE, use the final hidden vector C corresponding to the first input token, CLS, as the aggregate representation. The only new parameters are classification layer weights W in R K by H, where K is the number of labels. Compute a standard classification loss with C and W, log of softmax of C W transpose](/img/papers/bert/p4-glue-head.png)](/img/papers/bert/p4-glue-head.png)
>
> **What it says:** use "the final hidden vector $$C \in \mathbb{R}^H$$ corresponding to the first input token ([CLS]) as the aggregate representation". "The only new parameters introduced during fine-tuning are classification layer weights $$W \in \mathbb{R}^{K \times H}$$, where $$K$$ is the number of labels." The loss is "$$\log(\text{softmax}(CW^T))$$".
>
> **What it means:**
>
> Think of $$C$$ as a summary of the whole input, written as 768 numbers. The new matrix $$W$$ holds one row of 768 numbers for each label. Each row is a template, and a dot product says how well the summary fits that template.
>
> So the only thing that changes between tasks is $$K$$, the number of rows. For MNLI, $$K = 3$$; for SST-2, $$K = 2$$. This one line turns BERT into any classifier, and the loss is the usual log-probability of the right label.

> [!DEFINITION] Logits
> The raw scores a model gives each possible label, before softmax turns them into probabilities. They can be any number, positive or negative.

> [!DEFINITION] Loss (cross-entropy)
> A number that measures how wrong the model is on an example; training lowers it. For classification, the loss is $$-\log$$ of the probability the model gave to the right label. If the model gives the right label probability 1, the loss is 0. If it gives it 0.01, the loss is about 4.6.

The paper writes the loss in one breath. Let us write it out, for one example whose correct label is $$y$$:

$$
\text{logits} = C\,W^\top \in \mathbb{R}^{K},
\qquad
P(\text{label } k) = \frac{e^{\text{logits}_k}}{\sum_{m=1}^{K} e^{\text{logits}_m}},
\qquad
\text{loss} = -\log P(\text{label } y)
$$

where:

- $$C$$ is the final vector of the `[CLS]` token, a row of $$H = 768$$ numbers (for BERT-base);
- $$W$$ is the new weight matrix with $$K$$ rows (one per label) and $$H$$ columns. $$W^\top$$ is the same matrix flipped, so $$C\,W^\top$$ gives one number per label;
- $$\text{logits}_k$$ is the score of label $$k$$, the dot product of $$C$$ with row $$k$$ of $$W$$;
- the fraction is the softmax, which turns the $$K$$ scores into probabilities that add up to 1;
- $$y$$ is the correct label, and the loss is minus the log of its probability.

The paper's "$$\log(\text{softmax}(CW^T))$$" is the log-probability of the right label; training maximises it, which is the same as minimising the loss. (Real implementations also add a bias of $$K$$ numbers to the logits; the paper leaves it out of the formula.)

**A toy example you can check by hand**, with $$H = 4$$ and $$K = 3$$:

$$
C = (0.5,\ -1,\ 2,\ 0.1), \qquad W = \begin{pmatrix} 1 & 0 & 0.5 & 0 \\ 0 & 1 & -0.5 & 2 \\ -0.5 & 0.5 & 0 & 1 \end{pmatrix}
$$

Each logit is the dot product of $$C$$ with one row of $$W$$:

$$
\text{logit}_0 = (0.5)(1) + (-1)(0) + (2)(0.5) + (0.1)(0) = 1.50, \quad \text{logit}_1 = -1.80, \quad \text{logit}_2 = -0.65
$$

Softmax: $$e^{1.50} = 4.482$$, $$e^{-1.80} = 0.165$$, $$e^{-0.65} = 0.522$$, which add up to $$5.169$$. So $$P = (0.867,\ 0.032,\ 0.101)$$, and if the right label is 0 the loss is $$-\log 0.867 = 0.143$$.

<figure class="fig"><svg viewBox="0 0 760 204" role="img" aria-label="The GLUE classification head with toy numbers: the 4-number vector C times the transpose of the 3 by 4 matrix W gives three logits, and softmax turns them into probabilities 0.867, 0.032 and 0.101."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">The classification head, shape by shape (toy numbers: H = 4, K = 3)</text><text class="t-math" x="40.0" y="64.0" text-anchor="start">C</text><rect class="box-ghost" x="57.0" y="49.0" width="87.0" height="24.0" rx="4"/><g class="mark"><rect class="s1" x="60.0" y="52.0" width="18" height="18" rx="2" style="fill-opacity:0.37"/></g><g class="mark"><rect class="s1" x="81.0" y="52.0" width="18" height="18" rx="2" style="fill-opacity:0.56"/></g><g class="mark"><rect class="s1" x="102.0" y="52.0" width="18" height="18" rx="2" style="fill-opacity:0.95"/></g><g class="mark"><rect class="s1" x="123.0" y="52.0" width="18" height="18" rx="2" style="fill-opacity:0.22"/></g><text class="t-tick" x="60.0" y="92.0" text-anchor="start">1 × H</text><text class="t-note" x="170.0" y="70.0" text-anchor="middle">×</text><rect class="box-ghost" x="191.0" y="48.0" width="68.0" height="89.0" rx="5"/><rect class="s3" x="195.0" y="52.0" width="18" height="18" rx="2" style="fill-opacity:0.55"/><rect class="s3" x="216.0" y="52.0" width="18" height="18" rx="2" style="fill-opacity:0.18"/><rect class="s3" x="237.0" y="52.0" width="18" height="18" rx="2" style="fill-opacity:0.37"/><rect class="s3" x="195.0" y="73.0" width="18" height="18" rx="2" style="fill-opacity:0.18"/><rect class="s3" x="216.0" y="73.0" width="18" height="18" rx="2" style="fill-opacity:0.55"/><rect class="s3" x="237.0" y="73.0" width="18" height="18" rx="2" style="fill-opacity:0.37"/><rect class="s3" x="195.0" y="94.0" width="18" height="18" rx="2" style="fill-opacity:0.37"/><rect class="s3" x="216.0" y="94.0" width="18" height="18" rx="2" style="fill-opacity:0.37"/><rect class="s3" x="237.0" y="94.0" width="18" height="18" rx="2" style="fill-opacity:0.18"/><rect class="s3" x="195.0" y="115.0" width="18" height="18" rx="2" style="fill-opacity:0.18"/><rect class="s3" x="216.0" y="115.0" width="18" height="18" rx="2" style="fill-opacity:0.93"/><rect class="s3" x="237.0" y="115.0" width="18" height="18" rx="2" style="fill-opacity:0.55"/><text class="t-math" x="225.0" y="40.0" text-anchor="middle">Wᵀ</text><text class="t-tick" x="225.0" y="153.0" text-anchor="middle">H × K</text><text class="t-note" x="280.0" y="70.0" text-anchor="middle">=</text><rect class="box-ghost" x="302.0" y="49.0" width="66.0" height="24.0" rx="4"/><g class="mark"><rect class="s2" x="305.0" y="52.0" width="18" height="18" rx="2" style="fill-opacity:0.82"/></g><g class="mark"><rect class="s2" x="326.0" y="52.0" width="18" height="18" rx="2" style="fill-opacity:0.95"/></g><g class="mark"><rect class="s2" x="347.0" y="52.0" width="18" height="18" rx="2" style="fill-opacity:0.46"/></g><text class="t-math" x="305.0" y="40.0" text-anchor="start">logits</text><text class="t-tick" x="305.0" y="92.0" text-anchor="start">1 × K</text><line class="path" x1="395.0" y1="62.0" x2="455.0" y2="62.0" marker-end="url(#ah-on)"/><text class="t-tick" x="425.0" y="50.0" text-anchor="middle">softmax</text><rect class="s1" x="470" y="46" width="121.4" height="16" rx="3"/><text class="t-val" x="597.4" y="59.0" text-anchor="start">class 0: 0.867</text><rect class="s1" x="470" y="68" width="4.5" height="16" rx="3"/><text class="t-val" x="480.5" y="81.0" text-anchor="start">class 1: 0.032</text><rect class="s1" x="470" y="90" width="14.1" height="16" rx="3"/><text class="t-val" x="490.1" y="103.0" text-anchor="start">class 2: 0.101</text><text class="t-tick" x="20.0" y="168.0" text-anchor="start">logits = C Wᵀ = [1.50, -1.80, -0.65]   →   softmax = [0.867, 0.032, 0.101]</text><text class="t-tick" x="20.0" y="188.0" text-anchor="start">if the right class is 0: loss = −log 0.867 = 0.143.   In BERT-base: C has H = 768 numbers, W is K × 768, so K × 768 + K new weights.</text></svg><figcaption>The classification head, shape by shape, with the toy numbers: C (1 × H) times Wᵀ (H × K) gives K logits; softmax gives K probabilities. In BERT-base, H = 768.</figcaption></figure>

The same arithmetic on a real fine-tuned model, a public BERT-base fine-tuned on SST-2 (`textattack/bert-base-uncased-SST-2`), where label 1 means positive. (Here $$C$$ is the `[CLS]` vector after one small extra layer, the **pooler**, which is explained below.)

```text
"a gorgeous, witty, seductive movie."  gold label 1
  C W^T = [-4.316, 4.135]  (library: [-4.316, 4.135])
  softmax = [0.0002, 0.9998];  loss = -log P(gold) = 0.0002
"the plot is dull and the acting is worse."  gold label 0
  C W^T = [3.883, -3.500]  (library: [3.883, -3.499])
  softmax = [0.9994, 0.0006];  loss = -log P(gold) = 0.0006
```

After fine-tuning, the gap between the two logits is large (8.45 and 7.38), so the model is very sure, and right, on both.

<figure class="fig"><svg viewBox="0 0 760 280" role="img" aria-label="Sentence-level fine-tuning. The final vector of the [CLS] token goes through one new layer W (K rows, one per label) and a softmax. The probabilities on the right are an illustration."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Sentence-level tasks read one vector: the final vector of [CLS]</text><rect class="box-on" x="40.0" y="230.0" width="64.0" height="30.0" rx="6"/><text class="t-tick" x="72.0" y="249.5" text-anchor="middle">[CLS]</text><rect class="box" x="112.0" y="230.0" width="64.0" height="30.0" rx="6"/><text class="t-tick" x="144.0" y="249.5" text-anchor="middle">a</text><rect class="box" x="184.0" y="230.0" width="64.0" height="30.0" rx="6"/><text class="t-tick" x="216.0" y="249.5" text-anchor="middle">man</text><rect class="box" x="256.0" y="230.0" width="64.0" height="30.0" rx="6"/><text class="t-tick" x="288.0" y="249.5" text-anchor="middle">plays</text><rect class="box" x="328.0" y="230.0" width="64.0" height="30.0" rx="6"/><text class="t-tick" x="360.0" y="249.5" text-anchor="middle">[SEP]</text><rect class="box" x="400.0" y="230.0" width="64.0" height="30.0" rx="6"/><text class="t-tick" x="432.0" y="249.5" text-anchor="middle">a</text><rect class="box" x="472.0" y="230.0" width="64.0" height="30.0" rx="6"/><text class="t-tick" x="504.0" y="249.5" text-anchor="middle">person</text><rect class="box" x="544.0" y="230.0" width="64.0" height="30.0" rx="6"/><text class="t-tick" x="576.0" y="249.5" text-anchor="middle">...</text><rect class="box" x="616.0" y="230.0" width="64.0" height="30.0" rx="6"/><text class="t-tick" x="648.0" y="249.5" text-anchor="middle">[SEP]</text><rect class="box-1" x="30.0" y="140.0" width="650.0" height="56.0" rx="12"/><text class="t-big" x="355.0" y="166.0" text-anchor="middle">BERT (12 layers, all fine-tuned)</text><text class="t-tick" x="355.0" y="184.0" text-anchor="middle">every token looks at every other token</text><line class="edge" x1="72.0" y1="228.0" x2="72.0" y2="198.0" marker-end="url(#ah)"/><line class="edge" x1="144.0" y1="228.0" x2="144.0" y2="198.0" marker-end="url(#ah)"/><line class="edge" x1="216.0" y1="228.0" x2="216.0" y2="198.0" marker-end="url(#ah)"/><line class="edge" x1="288.0" y1="228.0" x2="288.0" y2="198.0" marker-end="url(#ah)"/><line class="edge" x1="360.0" y1="228.0" x2="360.0" y2="198.0" marker-end="url(#ah)"/><line class="edge" x1="432.0" y1="228.0" x2="432.0" y2="198.0" marker-end="url(#ah)"/><line class="edge" x1="504.0" y1="228.0" x2="504.0" y2="198.0" marker-end="url(#ah)"/><line class="edge" x1="576.0" y1="228.0" x2="576.0" y2="198.0" marker-end="url(#ah)"/><line class="edge" x1="648.0" y1="228.0" x2="648.0" y2="198.0" marker-end="url(#ah)"/><line class="edge" x1="72.0" y1="138.0" x2="72.0" y2="112.0" marker-end="url(#ah)"/><rect class="box-on" x="40.0" y="80.0" width="64.0" height="30.0" rx="6"/><text class="t-math" x="72.0" y="100.0" text-anchor="middle">C</text><text class="t-muted" x="112.0" y="92.0" text-anchor="start">768 numbers</text><text class="t-muted" x="112.0" y="106.0" text-anchor="start">(pooler: dense + tanh)</text><line class="edge" x1="106.0" y1="70.0" x2="300.0" y2="56.0" marker-end="url(#ah)"/><rect class="box-3" x="300.0" y="36.0" width="130.0" height="40.0" rx="8"/><text class="t-note" x="365.0" y="54.0" text-anchor="middle">W: K x 768</text><text class="t-muted" x="365.0" y="69.0" text-anchor="middle">the only new weights</text><line class="edge" x1="432.0" y1="56.0" x2="470.0" y2="56.0" marker-end="url(#ah)"/><rect class="box" x="470.0" y="36.0" width="100.0" height="40.0" rx="8"/><text class="t-note" x="520.0" y="61.0" text-anchor="middle">softmax</text><line class="edge" x1="572.0" y1="56.0" x2="600.0" y2="56.0" marker-end="url(#ah)"/><rect class="s3" x="604" y="34" width="54.6" height="11" rx="2"/><text class="t-tick" x="668.0" y="44.0" text-anchor="start">entailment</text><rect class="s3" x="604" y="51" width="4.2" height="11" rx="2"/><text class="t-tick" x="668.0" y="61.0" text-anchor="start">neutral</text><rect class="s3" x="604" y="68" width="1.2" height="11" rx="2"/><text class="t-tick" x="668.0" y="78.0" text-anchor="start">contradiction</text><text class="t-muted" x="740.0" y="92.0" text-anchor="end">example probabilities</text></svg><figcaption>The sentence-level head. All tokens go through BERT; only the final [CLS] vector C is read. One new matrix W turns it into K scores, and softmax turns the scores into probabilities. The probabilities drawn are an illustration.</figcaption></figure>

### Checking the formula in code

How many new weights is that? For a 3-label task, $$W$$ has $$3 \times 768 = 2{,}304$$ numbers, plus 3 for the bias: 2,307. We built the classifier by hand and compared it with the Hugging Face `BertForSequenceClassification` on the same weights:

```python
from transformers import AutoTokenizer, BertForSequenceClassification
import torch

tok = AutoTokenizer.from_pretrained("bert-base-uncased")
model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=3).eval()
enc = tok("A man is playing a guitar.", "A person is making music.", return_tensors="pt")
label = torch.tensor([0])

out = model(**enc, labels=label, output_hidden_states=True)
C = out.hidden_states[-1][:, 0]                       # final vector of [CLS], shape (1, 768)
pooled = torch.tanh(model.bert.pooler.dense(C))       # the "pooler", a small extra layer
W, b = model.classifier.weight, model.classifier.bias # W: (3, 768)
logits = pooled @ W.T + b                             # C W^T (+ bias)
loss = -torch.log_softmax(logits, -1)[0, label]       # -log softmax(C W^T)[y]
```

The real output (from [`bert_part4_heads.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part4_heads.py)):

```text
input tokens: ['[CLS]', 'a', 'man', 'is', 'playing', 'a', 'guitar', '.', '[SEP]', 'a', 'person', 'is', 'making', 'music', '.', '[SEP]']
C (final [CLS] vector): shape (1, 768);  W: shape (3, 768)  (K = 3 labels, H = 768)
logits from the library:  [-0.1763, -0.9611, 0.0659]
logits by hand (pooled C): [-0.1763, -0.9611, 0.0659]
loss from the library 1.004374  vs  -log softmax(C W^T)[label] by hand 1.004374
probabilities (untrained W, so they mean nothing yet): [0.366, 0.167, 0.467]
with the raw C instead of the pooled C the logits would be [-0.0016, -0.1106, -0.1406] (the library uses the pooled C)
new parameters for this task: 2,307 out of 109,484,547 (0.0021%)
```

The hand-written loss and the library's loss agree to all six printed decimals. The probabilities are meaningless here, because $$W$$ is still random: fine-tuning has not started.

<figure class="fig"><svg viewBox="0 0 760 236" role="img" aria-label="Number of new weights per task head (769 to 2,307) compared with the 109.5 million weights of BERT-base, which are all updated during fine-tuning."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">New weights added for each task, next to the 109.5 million that are fine-tuned</text><text class="t-tick" x="20.0" y="68.0" text-anchor="start">GLUE, K = 2 (SST-2)</text><rect class="s2" x="250" y="54" width="40.0" height="20" rx="3"/><text class="t-val" x="320.0" y="68.0" text-anchor="start">1,538</text><text class="t-tick" x="20.0" y="98.0" text-anchor="start">GLUE, K = 3 (MNLI)</text><rect class="s2" x="250" y="84" width="60.0" height="20" rx="3"/><text class="t-val" x="320.0" y="98.0" text-anchor="start">2,307</text><text class="t-tick" x="20.0" y="128.0" text-anchor="start">SQuAD (S and E)</text><rect class="s2" x="250" y="114" width="40.0" height="20" rx="3"/><text class="t-val" x="320.0" y="128.0" text-anchor="start">1,538</text><text class="t-tick" x="20.0" y="158.0" text-anchor="start">SWAG (one vector V)</text><rect class="s2" x="250" y="144" width="20.0" height="20" rx="3"/><text class="t-val" x="320.0" y="158.0" text-anchor="start">769</text><text class="t-tick" x="20.0" y="188.0" text-anchor="start">BERT-base itself (all trained)</text><rect class="s1" x="250" y="174" width="480" height="20" rx="3"/><text class="t-cell on" x="260.0" y="188.0" text-anchor="start">109,482,240</text><text class="t-muted" x="20.0" y="224.0" text-anchor="start">The new head is about 0.001% to 0.002% of the model. Fine-tuning still updates every one of the 109.5 million weights.</text></svg><figcaption>How many new weights each task adds: 1,538 for a two-label GLUE task, 2,307 for MNLI's three labels, 1,538 for SQuAD's S and E, and 769 for SWAG's single vector. Each count includes the bias numbers of the released code. All 109.5 million weights of BERT-base are updated during fine-tuning as well.</figcaption></figure>

> [!WARNING] One honest detail: the pooler
> The paper says the classifier reads $$C$$, the final `[CLS]` vector. The released code first passes $$C$$ through a **pooler**: one more dense layer with a tanh. It was trained in pre-training, together with next sentence prediction. The classifier reads that pooled vector. Our output shows that the raw $$C$$ would give different logits. The idea is the same, but the formula alone does not give the numbers of the released models.

> [!DEFINITION] tanh
> A smooth function that squashes any number into the range from -1 to 1. "Dense layer + tanh" means: multiply by a matrix, add a bias, then squash every number.

## The fine-tuning settings {§A.3}

With which settings is such a layer trained? Appendix A.3 answers.

> [!PAPER] · §A.3
> [![Appendix A.3: for fine-tuning, most hyperparameters are the same as in pre-training, except the batch size, learning rate and number of training epochs. Dropout is kept at 0.1. Batch size 16 or 32](/img/papers/bert/p4-a3.png)](/img/papers/bert/p4-a3.png)
> [![Appendix A.3 continued: learning rate 5e-5, 3e-5 or 2e-5; number of epochs 2, 3 or 4. Large data sets with 100k+ labeled examples were far less sensitive to the choice than small data sets; it is reasonable to run an exhaustive search and pick the best model on the development set](/img/papers/bert/p4-a3b.png)](/img/papers/bert/p4-a3b.png)
>
> **What it says:** everything is as in pre-training "with the exception of the batch size, learning rate, and number of training epochs". Dropout stays at 0.1. Good values: batch size 16 or 32; learning rate 5e-5, 3e-5 or 2e-5; 2, 3 or 4 epochs. Big datasets (100k+ examples) "were far less sensitive to hyperparameter choice than small data sets", and since fine-tuning is fast, you can simply try all combinations.
>
> **What it means:**
>
> Fine-tuning changes only three settings; everything else stays as in pre-training. The good values form a small grid: 2 batch sizes × 3 learning rates × 3 epoch counts = 18 runs per task. With runs that take minutes, you can try them all.
>
> The learning rates are 2 to 5 times smaller than in pre-training (1e-4). That is on purpose. The pre-trained weights are already good, and fine-tuning should adjust them a little, not overwrite them.
>
> This small grid is the recipe almost everyone used for BERT fine-tuning for years. The remark about small datasets matters too: with few examples, the result depends much more on the settings. [Our MRPC runs](bert-reading-the-glue-table.md) show this.

> [!DEFINITION] Hyperparameter
> A setting you choose before training, as opposed to a weight the model learns. Batch size, learning rate and number of epochs are hyperparameters.

> [!DEFINITION] Batch, learning rate and epoch
> A **batch** is the group of examples the model looks at before each weight update (here 16 or 32). The **learning rate** is how big each update step is; 2e-5 means 0.00002. An **epoch** is one full pass over the training data.

> [!DEFINITION] Development (dev) set and test set
> Labelled examples kept out of training. You use the **dev set** to make choices, like which learning rate is best. The **test set** is used once, at the end, to report the final score. For GLUE and SQuAD the test answers are hidden on an evaluation server.

> [!TIP] Try it yourself
> A classifier gives the scores $$(2, 0, -1)$$ for entailment, neutral and contradiction. The right label is neutral. What are its probability and the loss?

<details><summary>The answer</summary>

The exponentials are $$7.389$$, $$1$$ and $$0.368$$, with the sum $$8.757$$. Neutral gets $$1 / 8.757 = 0.114$$, and the loss is $$-\ln 0.114 = 2.170$$. The model was fairly sure of the wrong label, so it pays.

</details>

> [!TAKEAWAYS] Key takeaways
> - **GLUE** is nine small tests: single sentences, pairs that may mean the same, and pairs where one may follow from the other.
> - The new layer is one matrix $$W$$ with one row for each label. The score of a label is the dot product of $$C$$ with its row.
> - For three labels this is **2,307** new numbers, 0.0021% of the model. Our hand computation gives the same loss as the library, 1.004374.
> - The released code reads $$C$$ through the **pooler**. The formula of the paper leaves this out.
> - Settings: batch 16 or 32, learning rate 2e-5 to 5e-5, and 2 to 4 epochs. That makes 18 combinations.

## Check yourself

<details><summary>Why does the paper leave out the WNLI test?</summary>

No system could beat the score of always giving the most common label, 65.1%. So a comparison on this test would say little.

</details>

<details><summary>The learning rate of fine-tuning is smaller than in pre-training. Why?</summary>

The weights are already good. Large steps would overwrite what they know.

</details>

<details><summary>What happens to the score of a label if its row of <em>W</em> points the same way as <em>C</em>?</summary>

The dot product is large, so the label gets a high probability. Training turns the rows that way.

</details>

The exam is ready. Next: [how did BERT score, and can we repeat it?](bert-reading-the-glue-table.md)

<details>
<summary>Run it yourself</summary>

```bash
pip install torch transformers datasets
python bert_part4_heads.py            # the GLUE and SWAG layers checked by hand, on a CPU in seconds
```

<figure><img src="/img/papers/bert/part4-heads-run.png" alt="Terminal output of bert_part4_heads.py: the GLUE classifier logits and loss computed by hand match the library, and the SWAG scores match" loading="lazy" /><figcaption>The real output of bert_part4_heads.py.</figcaption></figure>

</details>

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [GLUE](https://arxiv.org/abs/1804.07461) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

