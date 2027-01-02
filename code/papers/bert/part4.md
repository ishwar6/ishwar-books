---
title: "One Model, Many Tasks: Fine-tuning"
description: "Section 3.2 of the BERT paper: every task becomes one or two texts in a fixed format and one small new layer. Why packing two texts together gives attention between them, the four task shapes of Figure 4, and why fine-tuning is cheap."
part: 4
covers: "§3.2, Appendix A.5, Figure 4"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

On Monday you need a model that says whether two questions mean the same. On Tuesday you need one that finds the answer in a manual. On Wednesday, one that marks names in contracts. Before BERT, these were three projects with three designs.

With BERT they are three short trainings of one model. It has read 3.3 billion words and learned to fill in blanks, but nobody has asked it to do anything useful yet. This page reads Section 3.2 of the paper. How do you plug a task into it, and why does one format fit them all?

## One model, many tasks {§3.2}

> [!PAPER] · §3.2
> [![Section 3.2, first paragraph: fine-tuning is straightforward since self-attention lets BERT model many downstream tasks by swapping out the appropriate inputs and outputs. Encoding a concatenated text pair with self-attention effectively includes bidirectional cross attention between two sentences](/img/papers/bert/p4-finetune-swap.png)](/img/papers/bert/p4-finetune-swap.png)
>
> **What it says:** fine-tuning is "straightforward": BERT handles many tasks, with one text or two, "by swapping out the appropriate inputs and outputs". Older systems first encoded the two texts separately and then compared them with a separate step called cross attention. BERT does both at once, because "encoding a concatenated text pair with self-attention effectively includes *bidirectional* cross attention between two sentences".
>
> **What it means:**
>
> Think of a kitchen machine with attachments that you can swap. The motor stays the same; only the attachment at the front changes. BERT is the motor. From task to task, the design of BERT stays the same, and so do the weights it starts from. Only what goes in and what comes out is swapped. Training then adjusts the weights a little for each task.
>
> The key sentence is the last one. Put a question and a passage into one sequence, `[CLS] question [SEP] passage [SEP]`, and let every token attend to every other token. A question word can now look at passage words, and a passage word can look at question words, in all 12 layers.
>
> That *is* cross attention, in both directions, for free. So BERT needs no special layer to match the two texts, and one architecture fits many tasks.

> [!DEFINITION] Cross attention
> Attention where the words of one text look at the words of another text. In older question-answering systems, one network read the question and another read the passage. A separate cross-attention layer let them look at each other.

> [!DEFINITION] Concatenated
> Joined end to end. Two texts concatenated into one sequence sit side by side, separated by a `[SEP]` token.

## Plugging a task into BERT {§3.2}

> [!PAPER] · §3.2
> [![Section 3.2, second paragraph, first half: for each task, plug in the task-specific inputs and outputs and fine-tune all the parameters end-to-end. Sentence A and B are analogous to sentence pairs in paraphrasing, hypothesis-premise pairs in entailment, question-passage pairs in question answering](/img/papers/bert/p4-finetune-inputs.png)](/img/papers/bert/p4-finetune-inputs.png)
> [![The paragraph continues in the right column: a degenerate text-empty pair in text classification or sequence tagging. Token representations go into an output layer for token-level tasks, the CLS representation into an output layer for classification](/img/papers/bert/p4-finetune-inputs2.png)](/img/papers/bert/p4-finetune-inputs2.png)
>
> **What it says:** for each task, "plug in the task-specific inputs and outputs into BERT and fine-tune all the parameters end-to-end". Sentence A and sentence B from pre-training become (1) the two sentences in paraphrasing, (2) the hypothesis and premise in entailment, (3) the question and passage in question answering, and (4) "a degenerate text-∅ pair" (one text and nothing) for classification or tagging. At the output, token vectors feed token-level tasks, and the `[CLS]` vector feeds classification.
>
> **What it means:**
>
> Pre-training taught BERT one fixed format: two slots, A and B, between special tokens. Fine-tuning keeps that format and only changes what fills the slots. A paraphrase task puts its two sentences there, and question answering puts the question in A and the passage in B. A single-text task leaves B empty: that is the "degenerate" pair.
>
> The output side is just as small. Either you read the vector of every token, or you read only the `[CLS]` vector. "End-to-end" means that every weight trains, not only the new layer on top.
>
> So this is the whole interface. Every task in the paper is described by two choices: what goes into slots A and B, and which output vectors you read.

> [!DEFINITION] End-to-end
> Training every weight of the whole system together, from the input tokens to the final answer, with one loss. Nothing is frozen.

> [!DEFINITION] Degenerate
> A trivial special case. A text-∅ pair is a pair whose second half is empty (∅ is the symbol for the empty set).

{{FIG:p4_inputs|The input side of every task. Pre-training taught BERT the format [CLS] A [SEP] B [SEP]. A paraphrase task puts its two sentences there; entailment puts the premise and the hypothesis; question answering puts the question and the passage; a single-text task leaves B empty.}}

The output side has only two cases:

- **Sentence-level tasks** (one answer per input, like "positive" or "entailment") read the final vector of `[CLS]`, called $$C$$, and add one small classification layer.
- **Token-level tasks** need one answer per token, such as a name tag or the start and end of an answer. They read the final vector of every token, $$T_1, T_2, \dots$$. One small layer is applied to each token.

### Why packing two texts into one sequence is enough

Section 3.2 also makes a claim that is easy to read past: "encoding a concatenated text pair with self-attention effectively includes bidirectional cross attention between two sentences". Before BERT, models for text pairs encoded each text on its own, then added a special layer to compare them. The paper names two such systems:

> [!PAPER] Parikh et al. (2016), A Decomposable Attention Model for Natural Language Inference · Figure 1
> [![Figure 1 of the decomposable attention paper: an attention grid between the words of two sentences, followed by Attend, Compare and Aggregate steps](/img/papers/bert/p4-x-decomp-fig1.png)](/img/papers/bert/p4-x-decomp-fig1.png)
>
> **What it says:** an **Attend** step builds a grid of attention between every word of sentence 1 and every word of sentence 2, then **Compare** and **Aggregate** steps turn it into a decision.
>
> **What it means:**
>
> Think of the words of two sentences written along two edges of a sheet of paper. Each cell of the grid says how much one word of sentence 1 relates to one word of sentence 2. That grid is the **Attend** step, and the rest of the model is built on it.
>
> In this older model, the grid is a separate step that people designed by hand. In BERT, the same grid is already one block of the self-attention table, when both sentences sit in one sequence. BERT gets the grid for free.

> [!PAPER] Seo et al. (2017), Bidirectional Attention Flow for Machine Comprehension · Figure 1
> [![Figure 1 of the BiDAF paper: separate character, word and contextual embedding layers for the context and the query, an attention flow layer with Query2Context and Context2Query attention, a modeling layer of LSTMs and an output layer for the start and end](/img/papers/bert/p4-x-bidaf-fig1.png)](/img/papers/bert/p4-x-bidaf-fig1.png)
>
> **What it says:** the passage ("context") and the question ("query") each get their own embedding and LSTM layers; an "attention flow layer" then computes attention in both directions (Query2Context and Context2Query), followed by more LSTMs and a start/end output layer.
>
> **What it means:**
>
> Count the layers in the figure: character embeddings, word embeddings, contextual LSTMs, the attention flow layer, modeling LSTMs and an output layer. People designed each one for reading comprehension. It is a custom machine for one product.
>
> This is what the introduction of the paper calls a heavily engineered architecture for one task. BERT replaces all of it with one general encoder and two new vectors. The attention in both directions, which BiDAF builds with care, comes from BERT's self-attention for free.

{{FIG:p4_pack_vs_cross|Left: BERT's packed input "[CLS] who sat ? [SEP] a cat sat . [SEP]" has one square attention table. The blue blocks are attention within each text; the orange blocks are attention between them, in both directions. Right: an older pair model's separate cross-attention, which is just one of BERT's orange blocks.}}

It is not just a picture. In a public BERT-base fine-tuned for SQuAD, given "Where was Ada born?" and "Ada Lovelace was born in London in 1815.", question words really do look at the passage, in every layer ([`bert_part4_math.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part4_math.py)):

```text
layer  1: question -> passage 0.190   passage -> question 0.107   question -> [CLS]/[SEP] 0.306
layer  6: question -> passage 0.170   passage -> question 0.072   question -> [CLS]/[SEP] 0.503
layer 10: question -> passage 0.191   passage -> question 0.196   question -> [CLS]/[SEP] 0.414
layer 12: question -> passage 0.087   passage -> question 0.045   question -> [CLS]/[SEP] 0.740
averaged over all 12 layers and heads, "born" (question) gives 0.162 of its attention to the passage
```

(Each number is the average share of attention, over all heads, that flows from one block to the other. Much of the rest goes to `[CLS]` and `[SEP]`, which many heads use as a resting place.)

### Figure 4: the four shapes of a task {§A.5}

The paper draws these cases in Appendix A.5.

> [!PAPER] · §A.5
> [![Appendix A.5: task-specific models are formed by incorporating BERT with one additional output layer, so a minimal number of parameters are learned from scratch. Tasks (a) and (b) are sequence-level, (c) and (d) are token-level](/img/papers/bert/p4-a5.png)](/img/papers/bert/p4-a5.png)
>
> **What it says:** each task model is BERT plus "one additional output layer, so a minimal number of parameters need to be learned from scratch". In Figure 4, "(a) and (b) are sequence-level tasks while (c) and (d) are token-level tasks". $$E$$ is the input embedding and $$T_i$$ the output vector of token $$i$$.
>
> **What it means:**
>
> "Learned from scratch" is the key phrase. A weight learned from scratch starts as random numbers and knows nothing. In BERT's task models, only the tiny output layer starts in this way.
>
> Everything else starts from pre-training. Think of a new employee who already speaks the language and knows the field: you only teach the details of the new job. That is why fine-tuning needs little data and little time.

> [!PAPER] · §A.5, Figure 4
> [![Figure 4 of the BERT paper: four diagrams. (a) Sentence pair classification (MNLI, QQP, QNLI, STS-B, MRPC, RTE, SWAG): the class label comes from C. (b) Single sentence classification (SST-2, CoLA): class label from C. (c) Question answering (SQuAD v1.1): start and end span read from the passage tokens. (d) Single sentence tagging (CoNLL-2003 NER): one tag per token, like O and B-PER](/img/papers/bert/p4-figure4.png)](/img/papers/bert/p4-figure4.png)
>
> **What it says:** the same blue BERT box appears four times. Only the input (one sentence or two) and the red arrows at the top (which output vectors are used) change.
>
> **What it means:**
>
> Compare the four blue boxes: they are identical. The same network, with the same starting weights, serves four very different kinds of task.
>
> Only two things change from panel to panel: how many sentences go in, and which red arrows come out at the top. That is the paper's claim of "minimal difference between the pre-trained architecture and the final downstream architecture", drawn as a picture.

How to read each panel:

- **(a) Sentence pair classification.** Two sentences go in; the red arrow comes out of $$C$$ only. Tasks: MNLI, QQP, QNLI, STS-B, MRPC, RTE, and SWAG.
- **(b) Single sentence classification.** One sentence; the arrow comes out of $$C$$. Tasks: SST-2, CoLA.
- **(c) Question answering.** Question and paragraph; the arrows come out of the *paragraph* tokens, marking where the answer starts and ends. Task: SQuAD v1.1.
- **(d) Single sentence tagging.** One sentence; an arrow comes out of *every* token with a tag such as `B-PER` (beginning of a person's name) or `O` (outside any name). Task: CoNLL-2003 NER, which comes with the [frozen features](bert-frozen-features.md).

## Fine-tuning is cheap {§3.2}

> [!PAPER] · §3.2, footnote 7
> [![Section 3.2, last paragraph: compared to pre-training, fine-tuning is relatively inexpensive. All results can be replicated in at most 1 hour on a single Cloud TPU, or a few hours on a GPU, starting from the exact same pre-trained model](/img/papers/bert/p4-finetune-cost.png)](/img/papers/bert/p4-finetune-cost.png)
> [![Footnote 7: for example, the BERT SQuAD model can be trained in around 30 minutes on a single Cloud TPU to achieve a Dev F1 score of 91.0%](/img/papers/bert/p4-footnote7.png)](/img/papers/bert/p4-footnote7.png)
>
> **What it says:** "All of the results in the paper can be replicated in at most 1 hour on a single Cloud TPU, or a few hours on a GPU, starting from the exact same pre-trained model." Footnote 7 gives an example: the SQuAD model trains "in around 30 minutes on a single Cloud TPU to achieve a Dev F1 score of 91.0%".
>
> **What it means:**
>
> Think of a medical degree and a short course. The degree takes years and costs a lot, but a doctor who has one learns a new procedure in a day. Pre-training is the degree; fine-tuning is the short course.
>
> The numbers show the gap. Pre-training took [4 days on 16 to 64 TPU chips](bert-the-training-run.md). Fine-tuning takes at most an hour on one Cloud TPU, and the SQuAD model of footnote 7 takes about 30 minutes.
>
> That gap is what made BERT practical for everyone. One team pays for pre-training once, and everyone else fine-tunes. The condition is "starting from the exact same pre-trained model": the expensive weights are shared.

> [!DEFINITION] TPU and GPU
> Chips built to do the big matrix multiplications of neural networks very fast. A **GPU** (graphics processing unit) started life drawing video-game graphics. A **TPU** (tensor processing unit) is Google's own chip, rented through Google Cloud.

> [!TIP] Try it yourself
> You add a layer for names: 9 possible tags for each token, with one bias for each tag. How many new weights is that on BERT-base? What share of 109.5 million is it?

<details><summary>The answer</summary>

$$9 \times 768 + 9 = 6{,}921$$ weights. That is $$6{,}921 / 109{,}500{,}000 = 0.0063\%$$. The same small layer is used at every token.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Fine-tuning swaps the inputs and the outputs.** Every task fills the format `[CLS]` A `[SEP]` B `[SEP]`. Slot B may stay empty.
> - One answer for the whole input is read from $$C$$. One answer for each token is read from the $$T_i$$.
> - Two texts in one sequence get **attention in both directions** for free. Older models had a special layer for it.
> - All weights train, but only a tiny layer starts from random numbers. So fine-tuning takes at most one hour on a Cloud TPU, and pre-training took 4 days.

## Check yourself

<details><summary>What does "degenerate text pair" mean?</summary>

A pair whose second text is empty. So a task with one text, such as sentiment, fits the same format.

</details>

<details><summary>In Figure 4, what changes from panel to panel?</summary>

How many texts go in, and which output vectors are read. The blue box, BERT itself, is the same.

</details>

<details><summary>Where is the attention between two texts inside BERT?</summary>

In the blocks of the attention table where the row is from one text and the column from the other. They exist in every layer.

</details>

Next: [nine language exams in one](bert-the-glue-exam.md), and the small matrix that answers them.

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [Decomposable attention](https://arxiv.org/abs/1606.01933) · [BiDAF](https://arxiv.org/abs/1611.01603) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-the-glue-exam
title: "The GLUE Exam and the Layer That Takes It"
description: "The nine GLUE tasks with examples, the fine-tuning settings, and the one new matrix W: its loss by hand, on a toy vector, on a real model and checked in code."
covers: "§4, §4.1, Appendices A.3 and B.1"
-->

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

{{FIG:p4_glue_shapes|The classification head, shape by shape, with the toy numbers: C (1 × H) times Wᵀ (H × K) gives K logits; softmax gives K probabilities. In BERT-base, H = 768.}}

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

{{FIG:p4_cls_head|The sentence-level head. All tokens go through BERT; only the final [CLS] vector C is read. One new matrix W turns it into K scores, and softmax turns the scores into probabilities. The probabilities drawn are an illustration.}}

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

{{FIG:p4_new_weights|How many new weights each task adds: 1,538 for a two-label GLUE task, 2,307 for MNLI's three labels, 1,538 for SQuAD's S and E, and 769 for SWAG's single vector. Each count includes the bias numbers of the released code. All 109.5 million weights of BERT-base are updated during fine-tuning as well.}}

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

<!--PAGE
slug: bert-reading-the-glue-table
title: "Reading the GLUE Table, and Trying It Ourselves"
description: "Table 1 of the BERT paper column by column, how its average is made, where the 4.5 and 7.0 points come from, and our own fine-tuning of BERT-base on SST-2 and MRPC."
covers: "§4.1, Table 1"
-->

82.1, 79.6, 75.1. These three averages made BERT famous. But a table of forty-five numbers can mislead a reader. Which of them are percentages? What exactly is averaged? Is the jump because of a new idea, or only to a larger model?

This page reads Table 1 slowly. Then we take the released model and follow the recipe on two of the tasks. Do we land near the printed numbers?

## Table 1: the GLUE results {§4.1}

> [!PAPER] · §4.1, footnote 9
> [![Footnote 9 of the BERT paper: the GLUE data set distribution does not include the Test labels, and we only made a single GLUE evaluation server submission for each of BERT-base and BERT-large](/img/papers/bert/p4-footnote9.png)](/img/papers/bert/p4-footnote9.png)
> [![From Section 4.1: BERT-base and OpenAI GPT are nearly identical in terms of model architecture apart from the attention masking; for MNLI, BERT obtains a 4.6% absolute accuracy improvement](/img/papers/bert/p4-gpt-arch.png)](/img/papers/bert/p4-gpt-arch.png)
>
> **What it says:** the test labels are secret, and the authors "only made a single GLUE evaluation server submission" for each model. And "BERT-base and OpenAI GPT are nearly identical in terms of model architecture apart from the attention masking".
>
> **What it means:**
>
> Think of an exam where you can hand in your answers as often as you like and see your mark each time. Sooner or later, you pass by luck. One submission per model means the test numbers were not tuned by many tries against the hidden labels.
>
> The second sentence makes the GPT row a fair comparison: same size, different mask. So the gap between BERT-base and GPT does not come from size. Other differences are left: both directions, the new training tasks, and more text, because GPT was trained on the books only. There are smaller ones too, such as larger batches. [The ablation studies](part-5-ablations.md) test the direction alone.

> [!PAPER] · §4.1, Table 1
> [![Table 1: GLUE test results. Columns MNLI matched and mismatched, QQP, QNLI, SST-2, CoLA, STS-B, MRPC, RTE and Average, with training set sizes below each name. Rows: Pre-OpenAI SOTA 74.0 average, BiLSTM+ELMo+Attn 71.0, OpenAI GPT 75.1, BERT-base 79.6, BERT-large 82.1](/img/papers/bert/p4-table1.png)](/img/papers/bert/p4-table1.png)
>
> **What it says:** GLUE **test** scores, "scored by the evaluation server". The number under each task name is its number of training examples. The Average leaves out WNLI. "F1 scores are reported for QQP and MRPC, Spearman correlations are reported for STS-B, and accuracy scores are reported for the other tasks." BERT-base averages **79.6** and BERT-large **82.1**, against 75.1 for OpenAI GPT.
>
> **What it means:**
>
> Read the last two rows against the GPT row. BERT-base wins every column, and BERT-large wins by more. The averages are 75.1 for GPT, 79.6 for BERT-base and 82.1 for BERT-large.
>
> BERT-base is the important row. It has the same size as GPT, so its 4.5 points over GPT do not come from size. BERT-large adds size on top, and gets 2.5 more points.

How to read it, column by column:

- **The small numbers under the names** are training-set sizes: MNLI has 392k examples, RTE only 2.5k. Keep these in mind: they explain where the biggest gains are.
- **MNLI-(m/mm)** has two numbers: the accuracy on the "matched" and on the "mismatched" test set. Matched texts have the same genres as the training data, mismatched texts have others. BERT-large: 86.7/85.9.
- **QQP, MRPC**: F1 scores. **STS-B**: Spearman correlation. **The rest**: accuracy.
- **Average**: the mean of the nine printed numbers. The caption says it is "slightly different than the official GLUE score" because WNLI is left out.

> [!DEFINITION] F1 for classification
> A score that balances two kinds of mistakes. **Precision**: of the pairs the model called "same meaning", how many really were? **Recall**: of the pairs that really were, how many did it find? F1 is their harmonic mean: $$F_1 = 2PR/(P+R)$$. It is used when one label is much more common than the other, where plain accuracy can look good by always guessing the common label.

> [!DEFINITION] Spearman correlation
> A number from -1 to 1 that says how well two rankings agree. STS-B asks for a similarity score; Spearman compares the order of the model's scores with the order of the human scores. 1 means the same order exactly.

> [!NOTE] A small inaccuracy in the caption
> The caption says accuracy is reported for "the other tasks", which would include CoLA. But GLUE scores CoLA with the **Matthews correlation**, a balanced score from -1 to 1 (Table 1 of the GLUE paper). So the CoLA column, 52.1 and 60.5 for BERT, is most likely that correlation and not an accuracy.

And the rows:

- **Pre-OpenAI SOTA**: the best published result on each task before OpenAI GPT, each from a different specialised system.
- **BiLSTM+ELMo+Attn**: the GLUE paper's own baseline, a recurrent network using ELMo features.
- **OpenAI GPT**: the left-to-right Transformer, fine-tuned the same way.
- **BERT-base and BERT-large**: one model each, one task at a time ("single-model, single task").

> [!PAPER] · §4.1
> [![Section 4.1: batch size 32, fine-tune for 3 epochs for all GLUE tasks; for each task the best learning rate among 5e-5, 4e-5, 3e-5 and 2e-5 on the Dev set. For BERT-large, fine-tuning was sometimes unstable on small datasets, so several random restarts were run and the best model on Dev selected](/img/papers/bert/p4-glue-setup.png)](/img/papers/bert/p4-glue-setup.png)
> [![Section 4.1 results: both BERT models outperform all systems on all tasks, with 4.5% and 7.0% average improvement over the prior state of the art. On the official GLUE leaderboard, BERT-large obtains 80.5, compared to OpenAI GPT with 72.8](/img/papers/bert/p4-glue-results.png)](/img/papers/bert/p4-glue-results.png)
>
> **What it says:** the settings: batch size 32, 3 epochs, and the best learning rate "(among 5e-5, 4e-5, 3e-5, and 2e-5) on the Dev set". For BERT-large, "fine-tuning was sometimes unstable on small datasets, so we ran several random restarts and selected the best model on the Dev set". The results: "4.5% and 7.0% respective average accuracy improvement over the prior state of the art", and on the official leaderboard BERT-large scores **80.5** against GPT's **72.8**.
>
> **What it means:**
>
> The settings are fixed: batch size 32 and 3 epochs, with the best of four learning rates. The grid of Appendix A.3 had three; 4e-5 is new here. For BERT-large on small datasets, the score jumped from run to run, so the authors kept the best of several restarts.
>
> The two averages check out against the table: $$79.6 - 75.1 = 4.5$$ and $$82.1 - 75.1 = 7.0$$, where 75.1 is OpenAI GPT's average, the best earlier row. Note these are **points**, though the paper writes "%".
>
> The leaderboard number 80.5 is the "GLUE score 80.5%" from the abstract. Its "7.7 point" improvement is $$80.5 - 72.8 = 7.7$$, against GPT's 72.8.

> [!DEFINITION] Random restart
> Running the same fine-tuning again with a different random seed: a different shuffle of the training data and a different random starting $$W$$. Small datasets can give very different results from run to run; restarting several times and keeping the best dev score hides the bad runs.

> [!PAPER] · §4.1
> [![BERT-large significantly outperforms BERT-base across all tasks, especially those with very little training data. The effect of model size is explored in Section 5.2](/img/papers/bert/p4-glue-size.png)](/img/papers/bert/p4-glue-size.png)
>
> **What it says:** BERT-large beats BERT-base everywhere, "especially those with very little training data".
>
> **What it means:**
>
> Look at the small tasks in Table 1. CoLA (8.5k examples) goes from 52.1 to 60.5, and RTE (2.5k) goes from 66.4 to 70.1. But the pattern is not clean. MRPC (3.5k) gains only 0.4 points and STS-B (5.7k) only 0.7, the two smallest gains in the table.
>
> Why would a bigger model help most when labels are scarce? One reading: a bigger model learns more in pre-training, so fine-tuning has less left to learn from the labels. With 2,500 examples, that head start counts a lot. [Does size help?](bert-does-size-help.md) looks at it in detail.

**The average, done by hand.** For BERT-large the nine numbers are 86.7, 85.9, 72.1, 92.7, 94.9, 60.5, 86.5, 89.3 and 70.1. They add up to 738.7, and $$738.7 / 9 = 82.1$$. So MNLI counts twice, once for each of its two numbers. The same sum gives 79.6 for BERT-base and 75.1 for GPT.

Such an average mixes accuracies, F1 scores and correlations. It is good for a ranking, but it is not a percentage of anything.

## Our own fine-tune: SST-2 and MRPC {§4.1}

Reading a results table is one thing. Let us run the recipe. We fine-tuned the released `bert-base-uncased` on two GLUE tasks with the paper's settings, on the GPU of the M5 Pro:

- **SST-2** (sentiment, 67,349 training sentences, 872 dev sentences);
- **MRPC** (paraphrase, 3,668 training pairs, 408 dev pairs).

The settings are batch size 32, 3 epochs, dropout 0.1, Adam with weight decay 0.01, and one fixed seed. For SST-2 the learning rate is 2e-5, one value from the paper's grid, without a search. It rises linearly over the first 10% of the steps and then falls linearly to zero, as in the released `run_classifier.py`. The classifier reads the pooled `[CLS]` vector, like the released code.

```python
model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2).to("mps")
opt = torch.optim.AdamW(groups, lr=2e-5, weight_decay=0.01)   # no decay on biases and LayerNorm
steps = 3 * math.ceil(len(train) / 32)                         # 3 epochs, batch 32
warm = int(0.1 * steps)                                        # 10% warmup, then linear decay
sched = LambdaLR(opt, lambda s: s / warm if s < warm else (steps - s) / (steps - warm))

for ids, tt, am, y in batches(train):                          # every weight is trained
    loss = model(input_ids=ids, token_type_ids=tt, attention_mask=am, labels=y).loss
    loss.backward(); clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step(); opt.zero_grad()
```

> [!DEFINITION] Warmup
> Starting training with a very small learning rate and raising it step by step. Big early steps on a fresh random $$W$$ can damage the pre-trained weights under it. Warmup avoids that.

> [!DEFINITION] Weight decay
> A small pull of every weight towards zero at each step, which keeps weights from growing without need. 0.01 is also the value from pre-training.

Here is the SST-2 run, the first and last lines of the real log ([`bert_part4_finetune.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part4_finetune.py)):

```text
task sst2: 67349 training examples, 872 dev examples, device mps
longest training input: 66 tokens; inputs cut at 128: 0
batch 32, 3 epochs = 6315 steps, learning rate 2e-05, warmup 631 steps, weight decay 0.01
before fine-tuning (random classifier layer): dev accuracy 0.4908
step   210/6315  epoch 1  train loss 0.5933  dev accuracy 0.8544  dev F1 0.8486  (82 s)
...
step  6300/6315  epoch 3  train loss 0.0790  dev accuracy 0.9255  dev F1 0.9279  (2888 s)
step  6315/6315  epoch 3  train loss 0.0487  dev accuracy 0.9255  dev F1 0.9279  (2894 s)
FINAL sst2 dev accuracy 0.9255 (807/872), dev F1 0.9279, training time 48.3 minutes
```

{{FIG:p4_curve|Our SST-2 run. Dev accuracy (blue) is above 0.9 by step 840, before the middle of the first epoch; training loss (orange) keeps falling for all three epochs.}}

**SST-2: 92.55% dev accuracy** (807 of 872 sentences right), after 6,315 steps. Before fine-tuning, with a random $$W$$, the same model scored 49.1%: a coin flip. The paper reports **92.7** for BERT-base on the SST-2 **dev** set (Table 5) and 93.5 on the hidden **test** set (Table 1). Our single run, with one learning rate and no search, lands at 92.55.

During training, dev accuracy touched 93.5% at step 2,520. We report the model at the end of the 3 epochs. To pick the best moment by its dev score would flatter the dev score.

Note how fast it learns: dev accuracy was already 85.4% after the first 210 steps, which is about 10% of one epoch. Almost all of the knowledge was already in the pre-trained weights; fine-tuning only has to connect it to the two labels.

The run took **48 minutes** on the M5 Pro, including 31 evaluations on the dev set. Other work ran at the same time, so treat this as an upper bound. That matches the paper's "a few hours on a GPU" comfortably.

**MRPC** is the opposite kind of task: only 3,668 training pairs. Here we did what the paper did for GLUE and ran all four learning rates from its grid, one run each, keeping everything else fixed:

| Learning rate | MRPC dev accuracy | F1 | Time |
|---|---|---|---|
| 5e-5 | 87.0% (355/408) | 90.9 | 2.7 min |
| 4e-5 | 84.8% (346/408) | 89.5 | 2.7 min |
| 3e-5 | 83.3% (340/408) | 88.6 | 2.7 min |
| 2e-5 | 83.3% (340/408) | 88.5 | 2.8 min |

{{FIG:p4_mrpc|MRPC dev accuracy for each of the paper's four learning rates, one run each with the same seed.}}

The best learning rate here is **5e-5**, with **87.0%** dev accuracy (355/408) and F1 90.9. The paper reports **86.7** dev accuracy for BERT-base on MRPC (Table 5). Three honest remarks:

- The same job is not even exactly repeatable. Before the grid, we had run the 2e-5 job once with the same seed and got **81.9%** (334/408), against 83.3% in the grid. Arithmetic on the Apple GPU is not bit-for-bit repeatable, and on 408 dev examples one changed answer moves accuracy by 0.25 points. The paper saw a related problem: with another random start, BERT-large was "sometimes unstable on small datasets". Its model-size study reports an average over 5 random restarts.
- The spread between learning rates is large for such a small dataset, which is exactly what Appendix A.3 warns about ("large data sets ... were far less sensitive to hyperparameter choice than small data sets").
- MRPC is lopsided: 68% of its pairs are paraphrases (the GLUE paper notes this), so always answering "yes" already scores about 68% on dev. Before fine-tuning, our random head answered "no" every time and scored 31.6%, the exact mirror image. This is why GLUE reports F1 next to accuracy for MRPC.

> [!TIP] Try it yourself
> Compute the average of the GPT row in the way of the paper: 82.1, 81.4, 70.3, 87.4, 91.3, 45.4, 80.0, 82.3, 56.0. Then count MNLI only once, with the mean of its two numbers. What changes?

<details><summary>The answer</summary>

The nine numbers add up to $$676.2$$, and $$676.2 / 9 = 75.1$$. With MNLI once, $$(82.1 + 81.4)/2 = 81.75$$, and the eight numbers add up to $$594.45$$. The average is $$74.3$$. The way of averaging alone moves the number by 0.8 points.

</details>

> [!TAKEAWAYS] Key takeaways
> - BERT-base averages **79.6** and BERT-large **82.1** on Table 1. GPT has 75.1. These are points, not percent.
> - BERT-base has the size of GPT, so its 4.5 points do not come from size. They can come from both directions, the new training tasks, more text, or smaller differences in the training.
> - The two largest gains of the large model are on small tasks: CoLA (+8.4) and RTE (+3.7). But two other small tasks, MRPC and STS-B, hardly gain.
> - Our own runs: **92.55%** on SST-2 (paper: 92.7) in 48 minutes, and **87.0%** on MRPC (paper: 86.7).
> - On small data, the same job gave 81.9% and 83.3%. One number from one run says little.

## Check yourself

<details><summary>Why did the authors send only one submission for each model?</summary>

The test labels are secret, but the server shows a score. With many tries, one could tune on the test by luck. One try keeps the score honest.

</details>

<details><summary>Our MRPC score is above the number in the paper. Did we do better?</summary>

No. We chose the best of four learning rates, and one answer more or less is 0.25 points. The two results agree within the noise.

</details>

<details><summary>Why is CoLA's 60.5 so much lower than the others?</summary>

It is most likely a Matthews correlation, where 0 means guessing and 1 is perfect. It must not be read like an accuracy.

</details>

A label for a whole text is the easy shape. Next: [how does BERT point at an answer?](bert-finding-the-answer-span.md)

<details>
<summary>Run it yourself</summary>

```bash
pip install torch transformers datasets
python bert_part4_finetune.py sst2        # fine-tune BERT-base on SST-2, a GPU helps
python bert_part4_finetune.py mrpc 5e-5   # MRPC with one learning rate; try the others too
```

<figure><img src="/img/papers/bert/part4-sst2-run.png" alt="Terminal output of the SST-2 fine-tuning run: dev accuracy every few hundred steps and the final result" loading="lazy" /><figcaption>The real log of the SST-2 fine-tuning run (bert_part4_finetune.py sst2).</figcaption></figure>

<figure><img src="/img/papers/bert/part4-mrpc-run.png" alt="Terminal output of the MRPC fine-tuning run with learning rate 5e-5" loading="lazy" /><figcaption>The real log of the best MRPC run (bert_part4_finetune.py mrpc 5e-5).</figcaption></figure>

</details>

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [GLUE](https://arxiv.org/abs/1804.07461) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-finding-the-answer-span
title: "Finding the Answer Span: SQuAD v1.1"
description: "How BERT answers a question by pointing at a start and an end: two new vectors, the span score on a toy table, a public model on 10,570 questions, EM and F1 by hand, and Table 2."
covers: "§4.2, Table 2"
-->

Question: "What does BERT stand for?" Take a marker and mark the answer in the abstract of the paper. You wrote nothing. You chose a first word and a last word.

This is the whole task of SQuAD v1.1, and for BERT it needs only two new vectors. How do two dot products for each word become an answer? And how do you mark an answer that is only half right?

## SQuAD v1.1: finding the answer in a paragraph {§4.2}

What a SQuAD example looks like, from the dataset's own paper:

> [!PAPER] Rajpurkar et al. (2016), SQuAD · §1, Figure 1
> [![Figure 1 of the SQuAD paper: a Wikipedia paragraph about precipitation and three questions whose answers, gravity, graupel and within a cloud, are each a segment of text from the passage](/img/papers/bert/p4-x-squad-fig1.png)](/img/papers/bert/p4-x-squad-fig1.png)
>
> **What it says:** a Wikipedia paragraph about precipitation, with three crowd-written questions. "Each of the answers is a segment of text from the passage": "gravity", "graupel", "within a cloud".
>
> **What it means:**
>
> Each answer is a piece of the passage, like a phrase marked with a highlighter. The model never has to *write* anything.
>
> It only has to point at a start word and an end word. That is why two vectors are enough.

> [!PAPER] · §4.2
> [![Section 4.2: the Stanford Question Answering Dataset, SQuAD v1.1, is a collection of 100k crowd-sourced question and answer pairs. Given a question and a passage from](/img/papers/bert/p4-squad-intro.png)](/img/papers/bert/p4-squad-intro.png)
> [![Section 4.2 continued: predict the answer text span in the passage. The question uses the A embedding and the passage the B embedding. Only a start vector S and an end vector E are introduced. The probability of word i being the start is a softmax of S dot T i over the paragraph. The score of a span from i to j is S dot T i plus E dot T j, and the maximum scoring span with j at least i is the prediction. The training objective is the sum of the log-likelihoods of the correct start and end positions. 3 epochs, learning rate 5e-5, batch size 32](/img/papers/bert/p4-squad-se.png)](/img/papers/bert/p4-squad-se.png)
>
> **What it says:** SQuAD v1.1 has "100k crowd-sourced question/answer pairs". Given a question and a Wikipedia passage that contains the answer, predict "the answer text span in the passage". The question goes into segment A, the passage into segment B. The only new weights are "a start vector $$S \in \mathbb{R}^H$$ and an end vector $$E \in \mathbb{R}^H$$". The start probability of word $$i$$ is $$P_i = e^{S \cdot T_i} / \sum_j e^{S \cdot T_j}$$, and the same for the end with $$E$$. A span from $$i$$ to $$j$$ scores $$S \cdot T_i + E \cdot T_j$$, and the best span with $$j \ge i$$ is the answer. Training maximises the log-likelihood of the correct start plus that of the correct end. Settings: 3 epochs, learning rate 5e-5, batch size 32.
>
> **What it means:**
>
> Think of two searchlights that move over the passage. The start vector $$S$$ lights up the word where the answer starts; the end vector $$E$$ lights up the word where it ends. Each light is one dot product with the output vector $$T_i$$ of each token.
>
> A softmax over the paragraph turns the dot products into probabilities. The best pair of start and end, with the end not before the start, is the answer.
>
> So a whole question-answering system comes from two vectors of 768 numbers each, 1,536 new weights in total. (The released code adds 2 bias numbers.) Everything else is the pre-trained BERT.

> [!DEFINITION] Span
> A continuous stretch of tokens inside a text, given by where it starts and where it ends. SQuAD answers are always spans of the passage, like "Bidirectional Encoder Representations from Transformers".

> [!DEFINITION] Crowd-sourced
> Written by many paid online workers rather than by the researchers. For SQuAD, workers read Wikipedia paragraphs and wrote questions whose answers are in the paragraph.

The start probability, written out:

$$
P^{\text{start}}_i = \frac{e^{S \cdot T_i}}{\sum_{j} e^{S \cdot T_j}}
$$

where:

- $$T_i$$ is the final vector of passage token $$i$$ (768 numbers);
- $$S$$ is the learned start vector (768 numbers), and $$S \cdot T_i$$ their dot product: one score per token, high when token $$i$$ "looks like the start of an answer to this question";
- the sum in the bottom runs over all tokens $$j$$ of the paragraph, so the probabilities over the paragraph add up to 1.

The end probability $$P^{\text{end}}_i$$ is the same with $$E$$ in place of $$S$$. To answer, pick the span that maximises

$$
\text{score}(i, j) = S \cdot T_i + E \cdot T_j \qquad \text{with } j \ge i
$$

where $$i$$ is the start token and $$j$$ the end token. The condition $$j \ge i$$ just says an answer cannot end before it starts. Adding the two dot products ranks the spans like multiplying the two probabilities, because the softmax bottoms are the same for every span. So this picks the most likely pair of start and end.

**A toy example.** A passage of four tokens, with these dot products:

$$
S \cdot T = (0.5,\ 1.0,\ 3.0,\ 0.2), \qquad E \cdot T = (2.8,\ 0.1,\ 1.0,\ 1.5)
$$

Every cell of the table is $$S \cdot T_i + E \cdot T_j$$. The largest number in the whole table is 5.8, at $$i = 2, j = 0$$: but that span ends before it starts. Among the cells with $$j \ge i$$ (on the diagonal or to the right of it), the best is 4.5, at $$i = 2, j = 3$$. The softmaxes give $$P^{\text{start}}_2 = 0.782$$ and $$P^{\text{end}}_3 = 0.181$$, so if (2, 3) is the true span, the training loss is $$-\log 0.782 - \log 0.181 = 0.245 + 1.709 = 1.954$$.

{{FIG:p4_span_grid|The toy span table. Rows are start positions i, columns end positions j, each cell is S·Tᵢ + E·Tⱼ. Cells below the diagonal (end before start) are not allowed; the highest of those, 5.8, is ignored. The best allowed span is (2, 3) with 4.5.}}

{{SCENE:pp_bt_span|The toy table as towers. First look for the highest of all: it ends before it starts. Then press "Legal spans": six towers fall, and the best answer that is left runs from token 2 to token 3.}}

The training loss for one example whose true answer starts at token $$s$$ and ends at token $$e$$:

$$
\text{loss} = -\log P^{\text{start}}_{s} - \log P^{\text{end}}_{e}
$$

That is the paper's "sum of the log-likelihoods of the correct start and end positions", with a minus sign so that lower is better.

### Running it

We did **not** fine-tune a SQuAD model ourselves. We used a public BERT-base that someone else fine-tuned on SQuAD v1.1, [`csarron/bert-base-uncased-squad-v1`](https://huggingface.co/csarron/bert-base-uncased-squad-v1). The span search is ours. First we check that the model has the paper's design. Its output layer is a $$2 \times 768$$ matrix: row 0 is $$S$$ and row 1 is $$E$$. Computing $$S \cdot T_i$$ by hand from the hidden states reproduces the model's start scores:

```python
W = model.qa_outputs.weight          # (2, 768): row 0 = S, row 1 = E
out = model(**enc, output_hidden_states=True)
T = out.hidden_states[-1][0]         # T_i for every token, (tokens, 768)
start_by_hand = T @ W[0] + model.qa_outputs.bias[0]     # S . T_i

def best_span(start, end, passage_tokens, max_len=30):
    """max over i <= j of S.T_i + E.T_j, inside the passage, at most 30 tokens long"""
    best = None
    for i in passage_tokens:
        for j in passage_tokens:
            if i <= j < i + max_len and (best is None or start[i] + end[j] > best[0]):
                best = (start[i] + end[j], i, j)
    return best
```

(The real script tries only the 20 best starts and the 20 best ends, like the released `run_squad.py`. That is much faster.) We used the paper's own abstract as the passage. The real output:

```text
SQuAD v1.1 model: the output layer is (2, 768) -> row 0 is the start vector S, row 1 the end vector E (H = 768)
  it also has a bias: start +0.0049, end +0.0048 (a constant added to every position, so it cancels in the softmax)
Q: What does BERT stand for?
   answer: "Bidirectional Encoder Representations from Transformers"  (tokens 21..30, span score S.T_i + E.T_j = 15.16)
   runner-up spans: "Bidirectional Encoder Representations from Transformers." 11.21; "Bidirectional Encoder Representations" 10.90
   most likely start tokens: bid 0.989, transformers 0.009, en 0.001
   check: |S.T_i by hand - model start logit| max = 1.0e-05; softmax with vs without bias differs by 3.6e-07
Q: What is the GLUE score of BERT?
   answer: "80.5%"  (tokens 91..94, span score S.T_i + E.T_j = 16.81)
   runner-up spans: "to 80.5%" 10.68; "80.5% and SQuAD v1.1 question answering Test F1 to 93.2" 10.14
   most likely start tokens: 80 0.996, to 0.002, pushing 0.001
   check: |S.T_i by hand - model start logit| max = 7.6e-06; softmax with vs without bias differs by 1.2e-08
Q: On how many tasks does BERT get new results?
   answer: "eleven"  (tokens 81..81, span score S.T_i + E.T_j = 11.59)
   runner-up spans: "eleven natural language processing tasks" 9.38; "eleven natural language processing" 6.92
   most likely start tokens: eleven 0.990, on 0.002, natural 0.002
   check: |S.T_i by hand - model start logit| max = 8.6e-06; softmax with vs without bias differs by 1.2e-07
Q: What does BERT learn from?
   answer: "Transformers"  (tokens 30..30, span score S.T_i + E.T_j = 9.87)
   runner-up spans: "Bidirectional Encoder Representations from Transformers" 7.65; "Transformers. BERT is designed to pre-train deep bidirectional representations from unlabeled text" 6.76
   most likely start tokens: transformers 0.810, bid 0.088, un 0.061
   check: |S.T_i by hand - model start logit| max = 6.7e-06; softmax with vs without bias differs by 7.5e-08
```

{{FIG:p4_span|Start and end probabilities over part of the passage for "What does BERT stand for?". Almost all the start probability sits on "bid" (the first piece of "Bidirectional") and almost all the end probability on "transformers", so the best span is the expansion of BERT.}}

Three things to notice:

- **The formula is exactly the model.** $$S \cdot T_i$$ computed by hand matches the model's start scores to about $$10^{-5}$$ (rounding noise of the GPU). The checkpoint also adds one bias number to every start score. The same number for every token does not change a softmax. In the output, the probabilities differ by less than $$10^{-6}$$.
- **"bid" is a word piece.** The tokenizer cut "Bidirectional" into [pieces](bert-how-text-becomes-tokens.md), and the answer starts at the first piece.
- **It can be wrong.** For "What does BERT learn from?", the model answered "Transformers". The right answer, "unlabeled text", is in the passage, but the phrase "Representations **from** Transformers" probably fooled it.

### Scoring on the full SQuAD v1.1 dev set

One passage proves nothing about quality. So we ran the same checkpoint, with our own span search, on **all** questions of the SQuAD v1.1 dev set. The answers are cleaned in the official way: lower case, no punctuation, no "a/an/the".

> [!DEFINITION] Exact match (EM) and F1 for SQuAD
> **EM** is 1 if the predicted answer is exactly one of the human answers (after normalisation), else 0. **F1** gives partial credit: it counts the words the prediction shares with a human answer, and combines precision and recall. Both are averaged over all questions and shown out of 100.

Written out, for one prediction and one gold answer, after normalising both (lowercase, remove punctuation and the words "a", "an", "the"):

$$
\text{precision} = \frac{\#\text{shared words}}{\#\text{predicted words}}, \qquad \text{recall} = \frac{\#\text{shared words}}{\#\text{gold words}}, \qquad F_1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
$$

When a question has several human answers, the score against the best-matching one counts. Worked examples:

```text
pred "Bidirectional Encoder Representations" | gold "Bidirectional Encoder Representations from Transformers"
   shared words 3, precision 1.000, recall 0.600, F1 0.750, EM 0
pred "the Broncos defeated the Panthers" -> "broncos defeated panthers" | gold "Denver Broncos" -> "denver broncos"
   shared words 1, precision 0.333, recall 0.500, F1 0.400, EM 0
```

For the first: $$F_1 = 2 \times 1 \times 0.6 / (1 + 0.6) = 0.75$$.

{{FIG:p4_f1|Two predictions scored against the gold answer, word by word. Shared words are highlighted. Missing two of five gold words gives F1 0.75; one shared word out of three predicted and two gold gives F1 0.4. Exact match is 0 for both.}}

Some passages do not fit in 384 tokens. Each of them is cut into windows of 384 tokens, and neighbouring windows share 128 tokens. (In the released code, each window starts 128 tokens after the one before.) The best span over all windows wins.

```text
SQuAD v1.1 dev: 10570 questions (10753 windows of 384 tokens, stride 128): EM 80.79, F1 88.08  (9.3 min)
   a miss: Q "What was the theme of Super Bowl 50?" predicted "to determine the champion of the National Football League (NFL) for the 2015 season", gold ""golden anniversary""
   a miss: Q "What was the theme of Super Bowl 50?" predicted "to determine the champion of the National Football League (NFL) for the 2015 season", gold ""golden anniversary""
   a miss: Q "How many times have the Panthers been in the Super Bowl?" predicted "eight", gold "2"
```

On all **10,570** dev questions, this checkpoint with our decoding scores **EM 80.79** and **F1 88.08**. Table 2 lists **80.8 EM and 88.5 F1** for the authors' own BERT-base on the same dev set. So a BERT-base fine-tuned by someone else, decoded by our 60 lines of span search, lands within half a point of the paper. (The checkpoint's model page reports EM 80.91 and F1 88.23 with its own code. Small details of the span search can explain such a gap.)

The misses are instructive. "What was the theme of Super Bowl 50?" appears twice, because the dev set has two copies of that question. Both times the model picked a long span about the purpose of the game instead of "golden anniversary".

"How many times have the Panthers been in the Super Bowl?" got the answer "eight", but "2" is right. The number comes from the right paragraph and belongs to the wrong fact.

### Table 2 {§4.2}

Two footnotes qualify Table 2:

> [!PAPER] · §4.2, footnotes 11 and 12
> [![Footnote 11 of the BERT paper: QANet is described in Yu et al. 2018, but the system has improved substantially after publication](/img/papers/bert/p4-footnote11.png)](/img/papers/bert/p4-footnote11.png)
> [![Footnote 12 of the BERT paper: the TriviaQA data used consists of paragraphs from TriviaQA-Wiki formed of the first 400 tokens in documents that contain at least one of the provided possible answers](/img/papers/bert/p4-footnote12.png)](/img/papers/bert/p4-footnote12.png)
>
> **What it says:** QANet on the leaderboard had "improved substantially after publication", so its published paper is not the system in the table. And the TriviaQA data BERT added uses "the first 400 tokens in documents, that contain at least one of the provided possible answers".
>
> **What it means:**
>
> Both footnotes are honesty notes. A leaderboard is a moving target: teams keep improving their systems after their paper comes out. So the QANet row is not the system of the QANet paper.
>
> The second note is about extra data. The "+TriviaQA" rows trained on more question-answer data than systems that used only SQuAD, so they are not directly comparable with them. The paper says how much the extra data adds.

> [!PAPER] · §4.2, Table 2
> [![Table 2: SQuAD 1.1 results. Top leaderboard systems on Dec 10th 2018: Human test EM 82.3 F1 91.2, #1 ensemble nlnet 86.0 and 91.7. Published: BiDAF+ELMo, R.M. Reader. Ours: BERT-base single dev EM 80.8 F1 88.5; BERT-large single 84.1 and 90.9; BERT-large ensemble 85.8 and 91.8; BERT-large single plus TriviaQA dev 84.2 and 91.1, test 85.1 and 91.8; BERT-large ensemble plus TriviaQA dev 86.2 and 92.2, test 87.4 and 93.2. The ensemble is 7 systems with different pre-training checkpoints and fine-tuning seeds](/img/papers/bert/p4-table2.png)](/img/papers/bert/p4-table2.png)
>
> **What it says:** dev and test scores, EM and F1, for the top leaderboard systems on 10 December 2018, the best published systems, and five BERT variants. The best BERT (an ensemble of 7, with TriviaQA) reaches **93.2 test F1**. BERT-base alone reaches 88.5 dev F1.
>
> **What it means:**
>
> The headline is 93.2 test F1, the abstract's SQuAD number. It is above the human F1 of 91.2 in the same table.
>
> That number comes from the strongest setting: an ensemble of 7 models with extra TriviaQA data. A single BERT-base, with no extras, reaches 88.5 dev F1. 

> [!DEFINITION] Ensemble
> Several models trained separately whose answers are combined. Here, "7x systems which use different pre-training checkpoints and fine-tuning seeds". Ensembles are usually a point or two better than any single member, and cost 7 times as much to run.

> [!PAPER] · §4.2
> [![Section 4.2: the top leaderboard systems may use any public data, so BERT first fine-tunes on TriviaQA before SQuAD. The best system outperforms the top leaderboard system by +1.5 F1 as an ensemble and +1.3 F1 as a single system; the single BERT model beats the top ensemble in F1](/img/papers/bert/p4-squad-trivia.png)](/img/papers/bert/p4-squad-trivia.png)
> [![Without TriviaQA fine-tuning data, we only lose 0.1-0.4 F1, still outperforming all existing systems by a wide margin](/img/papers/bert/p4-squad-trivia2.png)](/img/papers/bert/p4-squad-trivia2.png)
>
> **What it says:** leaderboard systems "are allowed to use any public data", so BERT is first fine-tuned on **TriviaQA**, another question-answering dataset, and then on SQuAD. The result beats the top leaderboard system "by +1.5 F1 in ensembling and +1.3 F1 as a single system". Without TriviaQA, "we only lose 0.1-0.4 F1".
>
> **What it means:**
>
> TriviaQA works like a practice exam before the real one. Leaderboard systems may use any public data, so BERT first trains on TriviaQA and then on SQuAD.
>
> The arithmetic: the ensemble's 93.2 test F1 minus the top leaderboard ensemble's 91.7 gives the "+1.5". And the single model with TriviaQA (91.8 test F1) beats that top *ensemble* (91.7). That is the sentence "our single BERT model outperforms the top ensemble system in terms of F1 score".
>
> But the extra data is a small boost, not the reason for the win. Without it, BERT loses only 0.1 to 0.4 F1. BERT-large alone, without TriviaQA, already reaches 90.9 dev F1.

> [!TIP] Try it yourself
> The model answers "in central London" and the human answer is "London". Compute the precision, the recall, F1 and EM.

<details><summary>The answer</summary>

One shared word. Precision is $$1/3$$, recall is $$1/1 = 1$$. So $$F_1 = 2 \times 0.333 \times 1 / 1.333 = 0.5$$. EM is 0, because the two texts are not the same.

</details>

> [!TAKEAWAYS] Key takeaways
> - The new weights are two vectors, $$S$$ and $$E$$: 1,536 numbers. $$S \cdot T_i$$ says how well token $$i$$ starts an answer, and $$E \cdot T_j$$ how well token $$j$$ ends it.
> - The answer is the span with the highest $$S \cdot T_i + E \cdot T_j$$ among the spans with $$j \ge i$$.
> - **EM** asks for the exact answer. **F1** gives credit for shared words.
> - A public BERT-base with our span search gets **EM 80.79 and F1 88.08** on 10,570 questions. The paper has 80.8 and 88.5.
> - The famous **93.2** needs seven BERT-large models together and extra training data.

## Check yourself

<details><summary>Why can the model never answer with a word that is not in the passage?</summary>

It gives scores only to the tokens of the passage. The answer is always a piece of it.

</details>

<details><summary>In the toy table, 5.8 is the largest number. Why is it not chosen?</summary>

It belongs to a start at token 2 and an end at token 0. An answer cannot end before it starts.

</details>

<details><summary>What does TriviaQA change?</summary>

Little. Without this extra training, BERT loses only 0.1 to 0.4 F1.

</details>

In SQuAD v1.1 there is always an answer. In life there often is none. Next: [when should BERT stay silent?](bert-no-answer-and-multiple-choice.md)

<details>
<summary>Run it yourself</summary>

```bash
pip install torch transformers datasets
python bert_part4_squad.py            # the span search, both SQuAD dev sets, with public models
```

<figure><img src="/img/papers/bert/part4-squad-run.png" alt="Terminal output of bert_part4_squad.py: the span search on the abstract, SQuAD v1.1 dev EM and F1, the SQuAD 2.0 null scores and the threshold search" loading="lazy" /><figcaption>The real output of bert_part4_squad.py.</figcaption></figure>

</details>

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [SQuAD](https://arxiv.org/abs/1606.05250) · [the public SQuAD model](https://huggingface.co/csarron/bert-base-uncased-squad-v1) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-no-answer-and-multiple-choice
title: "No Answer, and Multiple Choice: SQuAD v2.0 and SWAG"
description: "How BERT says that a text holds no answer, with a threshold tuned on 11,873 questions, and how one vector picks the best of four endings. Tables 3 and 4 of the paper."
covers: "§4.3, §4.4, Tables 3 and 4"
-->

You ask a passage about BERT: "Who won the football world cup in 2018?" A model that must always mark some words will mark nonsense. A useful model says: it is not in here.

This page reads the last two experiments of Section 4. The first teaches BERT to give no answer, without a single new weight. The second gives it four endings of a story and asks for the best one. In both, we ask: what is compared with what?

## SQuAD v2.0: when there is no answer {§4.3}

> [!PAPER] Rajpurkar, Jia, Liang (2018), Know What You Don't Know (SQuAD 2.0) · Figure 1
> [![Figure 1 of the SQuAD 2.0 paper: a paragraph about the Endangered Species Act with two unanswerable questions written by crowdworkers, each with a plausible but incorrect answer](/img/papers/bert/p4-x-squad2-fig1.png)](/img/papers/bert/p4-x-squad2-fig1.png)
>
> **What it says:** "Two unanswerable questions written by crowdworkers, along with plausible (but incorrect) answers." The questions use words from the paragraph ("1937 treaty"), but the paragraph does not answer them.
>
> **What it means:**
>
> These questions are traps. They reuse words from the paragraph, such as "1937 treaty", but the paragraph does not answer them. Each one even has a "plausible (but incorrect)" answer that a careless reader would pick.
>
> A model that just matches words will answer confidently and be wrong. To score well, a model must also learn when to say "there is no answer".

> [!PAPER] · §4.3
> [![Section 4.3: SQuAD 2.0 allows that no short answer exists in the paragraph. Questions without an answer are treated as having an answer span that starts and ends at the CLS token. For prediction, compare the score of the no-answer span s null equal to S dot C plus E dot C to the score of the best non-null span](/img/papers/bert/p4-squad2.png)](/img/papers/bert/p4-squad2.png)
> [![Section 4.3 continued: s hat i j equals the max over j at least i of S dot T i plus E dot T j. Predict a non-null answer when s hat is greater than s null plus tau, where the threshold tau is selected on the dev set to maximize F1. No TriviaQA. 2 epochs, learning rate 5e-5, batch size 48. A +5.1 F1 improvement over the previous best system](/img/papers/bert/p4-squad2b.png)](/img/papers/bert/p4-squad2b.png)
>
> **What it says:** SQuAD 2.0 adds questions whose answer is **not** in the paragraph, "making the problem more realistic". BERT's fix is "simple": an unanswerable question is trained as if its answer were the span that starts and ends at `[CLS]`. At prediction time, compare the no-answer score $$s_{\text{null}} = S \cdot C + E \cdot C$$ with the best real span score $$\hat{s}_{i,j} = \max_{j \ge i} S \cdot T_i + E \cdot T_j$$, and answer only when $$\hat{s}_{i,j} > s_{\text{null}} + \tau$$, with the threshold $$\tau$$ "selected on the dev set to maximize F1". Settings: 2 epochs, learning rate 5e-5, batch size 48, no TriviaQA. Result: "+5.1 F1" over the previous best system.
>
> **What it means:**
>
> Think of a multiple-choice test that adds one more option to every question: "none of the above". BERT puts that option at the `[CLS]` token. An unanswerable question is trained as if its answer were the span from `[CLS]` to `[CLS]`.
>
> Not a single new weight is needed. The same $$S$$ and $$E$$ learn to point at `[CLS]` when there is nothing to find. At prediction time, the best real span must beat the `[CLS]` option by more than a margin $$\tau$$.
>
> The margin works like a dial. A larger $$\tau$$ makes the model more careful, and the paper sets it on the dev set for the best F1. 

A reminder from SQuAD v1.1: $$T_i$$ is BERT's final vector for token $$i$$, and $$S$$ and $$E$$ are two learned vectors. $$S \cdot T_i$$ scores token $$i$$ as the start of the answer, and $$E \cdot T_j$$ scores token $$j$$ as its end. In training, the softmax over the positions now includes the `[CLS]` token.

The decision rule, written out:

$$
\text{answer with the best span if } \;\hat{s}_{i,j} > s_{\text{null}} + \tau, \quad \text{otherwise say "no answer"}
$$

where:

- $$s_{\text{null}} = S \cdot C + E \cdot C$$ is the score of the "span" that starts and ends at `[CLS]` ($$C$$ is the final vector of `[CLS]`);
- $$\hat{s}_{i,j}$$ is the score of the best real span inside the passage, with $$j \ge i$$;
- $$\tau$$ (the Greek letter tau) is a **threshold**: a number you choose. A larger $$\tau$$ makes the model more careful (it answers less often).

> [!DEFINITION] Threshold
> A cut-off value. The model answers only if the best span beats the no-answer option by more than $$\tau$$. The paper tries values of $$\tau$$ on the dev set and keeps the one with the best F1.

We used a public checkpoint, [`deepset/bert-base-uncased-squad2`](https://huggingface.co/deepset/bert-base-uncased-squad2), which others fine-tuned on SQuAD 2.0. The passage is the abstract of the BERT paper. We computed both scores for two questions that it answers and two that it does not:

```python
s_null = start[0] + end[0]                 # S.C + E.C: [CLS] is token 0
s_hat, i, j = best_span(start, end, passage_tokens)
answer = passage[i..j] if s_hat > s_null + tau else "no answer"
```

```text
SQuAD 2.0 Q: What does BERT stand for?
   s_null = S.C + E.C = 10.18;  best span "Bidirectional Encoder Representations from Transformers" scores 23.25;  difference +13.07
SQuAD 2.0 Q: What is the GLUE score of BERT?
   s_null = S.C + E.C = 11.64;  best span "80.5%" scores 22.88;  difference +11.24
SQuAD 2.0 Q: Who won the football world cup in 2018?
   s_null = S.C + E.C = 21.13;  best span "BERT" scores 1.22;  difference -19.92
SQuAD 2.0 Q: How many layers does BERT have?
   s_null = S.C + E.C = 13.19;  best span "all" scores 16.16;  difference +2.97
```

Now the full rule, with the two parts of each score and with $$\tau = 4.00$$:

```text
Q: What does BERT stand for?
   s_null = S.C + E.C = 5.08 + 5.10 = 10.18
   best span "Bidirectional Encoder Representations from Transformers": S.T_i + E.T_j = 11.69 + 11.56 = 23.25
   tau = +4.00: 23.25 > 14.18 ?  yes -> answer
Q: Who won the football world cup in 2018?
   s_null = S.C + E.C = 10.51 + 10.63 = 21.13
   best span "BERT": S.T_i + E.T_j = 0.33 + 0.89 = 1.22
   tau = +4.00: 1.22 > 25.13 ?  no -> no answer
Q: How many layers does BERT have?
   s_null = S.C + E.C = 6.61 + 6.58 = 13.19
   best span "all": S.T_i + E.T_j = 8.45 + 7.71 = 16.16
   tau = 0:     16.16 > 13.19 ?  yes -> answer
   tau = +4.00: 16.16 > 17.19 ?  no -> no answer
```

The last question shows what $$\tau$$ is for. The abstract does not say how many layers BERT has, and the best span ("all") is nonsense. With $$\tau = 0$$ the model would answer it; with $$\tau = 4$$ it correctly declines.

{{FIG:p4_null|Best span score minus the no-answer score for four questions. Positive bars: a span wins and the model answers. Negative bars: the [CLS] option wins and the model says there is no answer. This uses a threshold of 0.}}

Read the differences:

- For the two answerable questions, the best span beats the no-answer score easily (+13.07 and +11.24).
- For the football question, nothing in the passage fits: the best span ("BERT") scores only 1.22, while `[CLS]` scores 21.13. The model says "no answer", which is right.
- The last question is the interesting one. "How many layers does BERT have?" sounds like it should be answerable, but the abstract never says. With $$\tau = 0$$ the model answers "**all**" (from "in all layers"), because that span beats $$s_{\text{null}}$$ by +2.97. That is a wrong answer, and the kind of mistake that the threshold $$\tau$$ exists to reduce. With $$\tau$$ over 2.97, the model gives no answer.

### Choosing τ on the dev set

Two scores appear here. **EM** is the share of questions answered exactly right. **F1** also gives credit for shared words. For a question without an answer, both are 100 if the model says "no answer" and 0 if not.

The paper picks $$\tau$$ "on the dev set to maximize F1". We did that on the full SQuAD 2.0 dev set. For every question, we stored $$\hat{s}_{i,j} - s_{\text{null}}$$. Then we tried thresholds from -6 to +6 in steps of 0.25.

```text
SQuAD v2.0 dev: 11873 questions, 5945 have no answer
   tau = 0:    F1 78.47, EM 75.47, answers 56.7% of questions
   best tau = +4.00: F1 78.98, EM 76.22, answers 52.1% of questions  (8.2 min)
```

{{FIG:p4_tau|SQuAD 2.0 dev F1 as the threshold changes. Too low and the model answers questions that have no answer; too high and it refuses questions it could answer. The best tau sits in between.}}

Of the 11,873 dev questions, 5,945 have no answer. With $$\tau = 0$$, the checkpoint gets F1 78.47. The best threshold on this dev set is $$\tau = +4.00$$, which gives **F1 78.98** (EM 76.22) and makes the model answer 52.1% of the questions. The paper reports only BERT-large on SQuAD 2.0 (81.9 dev F1 in Table 3), so we have no BERT-base number to compare with. The checkpoint's model page reports 78.62 F1 with its own code.

One caution, also for the paper: if you choose $$\tau$$ on the dev set, the dev score looks a little too good. So the number that counts is the **test** score. The SQuAD organisers compute it on hidden answers, with the $$\tau$$ from the dev set.

### Table 3 {§4.3}

> [!PAPER] · §4.3, Table 3
> [![Table 3: SQuAD 2.0 results, excluding systems that use BERT. Human dev EM 86.3 F1 89.0, test 86.9 and 89.5. Number 1 single MIR-MRC test 74.8 and 78.0. Number 2 nlnet 74.2 and 77.1. Published unet ensemble 71.4 and 74.9, SLQA+ 71.4 and 74.4. BERT-large single dev 78.7 and 81.9, test 80.0 and 83.1](/img/papers/bert/p4-table3.png)](/img/papers/bert/p4-table3.png)
>
> **What it says:** one BERT row: BERT-large, a single model, **80.0 EM and 83.1 F1** on the test set. The best earlier single system on the leaderboard had 78.0 test F1.
>
> **What it means:**
>
> The arithmetic: $$83.1 - 78.0 = 5.1$$, the "+5.1 F1" in the text and in the abstract. The table leaves out systems that use BERT, so the comparison is with the best earlier system.
>
> Unlike on SQuAD v1.1, humans are still clearly ahead here, with 89.5 test F1. Knowing when to say "no answer" is harder than finding an answer that is there.

## SWAG: choosing the best ending {§4.4}

> [!PAPER] Zellers et al. (2018), SWAG · Table 1
> [![Table 1 of the SWAG paper: three examples, a woman at a piano, a girl at monkey bars and a woman blow drying a dog, each with four possible endings and the correct one in bold; adversarial filtering ensures that stylistic models find all options equally appealing](/img/papers/bert/p4-x-swag-table1.png)](/img/papers/bert/p4-x-swag-table1.png)
>
> **What it says:** each example is a sentence and four endings; "the correct answer is bolded". The wrong endings were chosen by **adversarial filtering** so that "stylistic models find all options equally appealing".
>
> **What it means:**
>
> Read the piano example. Every ending is fluent and on topic, so surface cues such as style or word choice do not help. That is what the filtering was for.
>
> Choosing well needs commonsense. You sit at a piano and set your fingers on the keys; you do not "smile with someone as the music plays" by default. A model must know how such scenes usually go.

> [!DEFINITION] Adversarial filtering
> Building a test by keeping only the wrong answers that fool existing models. The test is then hard on purpose for the models of its time.

> [!PAPER] · §4.4
> [![Section 4.4: SWAG contains 113k sentence-pair completion examples for grounded commonsense inference; choose the most plausible continuation among four choices. Construct four input sequences, each the given sentence plus one possible continuation. The only new parameter is a vector whose dot product with C gives a score for each choice, normalized with softmax. 3 epochs, learning rate 2e-5, batch size 16. BERT-large outperforms ESIM+ELMo by +27.1% and OpenAI GPT by 8.3%](/img/papers/bert/p4-swag.png)](/img/papers/bert/p4-swag.png)
>
> **What it says:** SWAG has "113k sentence-pair completion examples that evaluate grounded commonsense inference". Given a sentence, "choose the most plausible continuation among four choices". BERT reads four sequences, each "the given sentence (sentence A) and a possible continuation (sentence B)". The only new parameter is "a vector whose dot product with the [CLS] token representation $$C$$ denotes a score for each choice", followed by a softmax over the four. Settings: 3 epochs, learning rate 2e-5, batch size 16.
>
> **What it means:**
>
> Think of a judge who tastes four dishes, one after another, and gives each a mark. BERT reads four separate sequences, each the sentence plus one ending. One new vector turns each `[CLS]` output into a mark.
>
> A softmax then compares the four marks. So a multiple-choice task is solved with one vector of 768 numbers. It shows how far "swap the inputs and outputs" stretches.

> [!DEFINITION] Commonsense inference
> Using everyday knowledge about the world to guess what happens next. "She opened the fridge and..." is much more likely to continue with "took out the milk" than "flew to the moon". "Grounded" means the questions are about concrete, everyday situations.

The scoring, written out for the four choices $$k = 1, \dots, 4$$:

$$
s_k = C_k \cdot w, \qquad P(\text{choice } k) = \frac{e^{s_k}}{\sum_{m=1}^{4} e^{s_m}}
$$

Here $$C_k$$ is the `[CLS]` vector when BERT reads "sentence + ending $$k$$". $$w$$ is the one new vector (768 numbers), and the softmax runs across the four choices. Unlike GLUE, the softmax is not over labels of one input, but over four separate inputs.

A toy example with $$H = 4$$: four `[CLS]` vectors and one learned vector $$w = (2, -1, 0.5, 1)$$. The four are $$C_1 = (0.9, 0.2, -0.1, 0.4)$$, $$C_2 = (-0.3, 0.8, 0.5, -0.6)$$, $$C_3 = (0.1, -0.7, 0.9, 0)$$ and $$C_4 = (0.4, 0.1, -0.2, -0.9)$$.

$$
s_1 = (2)(0.9) + (-1)(0.2) + (0.5)(-0.1) + (1)(0.4) = 1.95, \quad s_2 = -1.75, \quad s_3 = 1.35, \quad s_4 = -0.30
$$

Softmax over the four scores gives $$(0.596,\ 0.015,\ 0.327,\ 0.063)$$. If ending 1 is right, the loss is $$-\log 0.596 = 0.518$$.

{{FIG:p4_swag|SWAG. Each ending is paired with the sentence and read by BERT on its own. One learned vector w turns each [CLS] vector into a score, and a softmax across the four scores picks the ending.}}

The head in code, checked against `BertForMultipleChoice` (untrained, so the probabilities mean nothing yet; the point is the shapes and the arithmetic):

```python
e = tok([ctx] * 4, endings, return_tensors="pt", padding=True)
e = {k: v.unsqueeze(0) for k, v in e.items()}                # (1 example, 4 choices, tokens)
C = model.bert(**{k: v.view(4, -1) for k, v in e.items()}).pooler_output   # (4, 768)
scores = C @ model.classifier.weight.T + model.classifier.bias           # (4, 1): one score each
probs = torch.softmax(scores.view(1, 4), -1)                 # softmax across the 4 choices
```

```text
SWAG input: (1, 4, 16) = (batch, 4 choices, tokens); the vector w: (1, 768)
scores C.w by hand: [-0.3572, 0.141, -0.337, -0.0369];  library: [-0.3572, 0.141, -0.337, -0.0369]
softmax over the 4 choices (untrained w): [0.198, 0.326, 0.202, 0.273]
```

> [!PAPER] · §4.4, Table 4
> [![Table 4: SWAG dev and test accuracies. ESIM+GloVe 51.9 and 52.7, ESIM+ELMo 59.1 and 59.2, OpenAI GPT test 78.0, BERT-base dev 81.6, BERT-large dev 86.6 and test 86.3. Human expert 85.0, human with 5 annotations 88.0, measured with 100 samples](/img/papers/bert/p4-table4.png)](/img/papers/bert/p4-table4.png)
>
> **What it says:** BERT-large reaches **86.3%** test accuracy. The SWAG authors' own baseline (ESIM+ELMo) has 59.2, OpenAI GPT 78.0. A human expert, measured on 100 samples, scored 85.0.
>
> **What it means:**
>
> The arithmetic: $$86.3 - 59.2 = 27.1$$ and $$86.3 - 78.0 = 8.3$$. These are the "+27.1%" and "8.3%" of the text, and again they are points, not percent.
>
> The striking row is the human one. A human expert scored 85.0 and a single BERT-large scored 86.3, so on this test one model matched an expert human. The human score comes from only 100 samples, so read it as a rough mark.

> [!DEFINITION] ESIM and GloVe
> **ESIM** is a 2017 network designed specially for sentence-pair inference. **GloVe** is a classic set of fixed word vectors from 2014. "ESIM+ELMo" is ESIM with ELMo's contextual vectors as input features: the feature-based approach.

SWAG was built in 2018 to be hard for the models of its day. Within months, a fine-tuned BERT came close to human scores on it. This happened to many benchmarks after BERT: a test is published, and a larger pre-trained model nearly solves it.

> [!TIP] Try it yourself
> For a question, the no-answer score is $$s_{\text{null}} = 6.0$$ and the best span has the score $$9.0$$. What does the model do with $$\tau = 2$$, and with $$\tau = 4$$?

<details><summary>The answer</summary>

With $$\tau = 2$$: $$9.0 > 8.0$$, so it answers. With $$\tau = 4$$: $$9.0 > 10.0$$ is false, so it says "no answer". The same model is bold or careful, and only one number has changed.

</details>

> [!TAKEAWAYS] Key takeaways
> - In SQuAD v2.0, "no answer" is the span at `[CLS]`. Its score is $$S \cdot C + E \cdot C$$.
> - BERT answers only if the best span beats that score by more than $$\tau$$. On our dev run, $$\tau = 4.00$$ raised F1 from 78.47 to **78.98**.
> - BERT-large gets **83.1** test F1, 5.1 points over the best earlier system. Humans get 89.5.
> - For **SWAG**, BERT reads four texts, one for each ending. One new vector scores them, and a softmax compares them. BERT-large gets **86.3%**.

## Check yourself

<details><summary>Why does a model with <em>τ</em> = 0 answer "all" to "How many layers does BERT have?"</summary>

The best span has 16.16 and the no-answer score is 13.19. Nothing asks for a clear win. With $$\tau = 4$$ it must reach 17.19, and it stays silent.

</details>

<details><summary>Why does choosing <em>τ</em> on the dev set make the dev score look better?</summary>

The same questions are used to choose and to report. The fair number comes from questions that were not used for the choice.

</details>

<details><summary>How does the softmax of SWAG differ from that of GLUE?</summary>

In GLUE it runs over the labels of one input. In SWAG it runs over four inputs, each with its own $$C$$.

</details>

BERT wins nearly everywhere. Next we take it apart: [which piece makes the difference?](part-5-ablations.md)

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [SQuAD 2.0](https://arxiv.org/abs/1806.03822) · [SWAG](https://arxiv.org/abs/1808.05326) · [the public SQuAD 2.0 model](https://huggingface.co/deepset/bert-base-uncased-squad2) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)
