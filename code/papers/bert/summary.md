---
title: "The Whole Paper on One Page: Guess the Hidden Word"
label: Summary
order: -1
description: "BERT from start to end in one sitting: the problem, seven ideas with one equation each, one drawing of the whole system, the results in one table, and the limits."
covers: "The whole paper, §1 to §6 and the main appendices"
date: 2027-01-02
tags: [bert, transformers, nlp, pre-training, summary]
---

Read this and guess the missing word: "I went to the ____". Shop? Park? Doctor? Now read on: "to deposit my paycheck". It is a bank, and the clue stood on the right.

In 2018, the usual language model read from left to right only. It would have guessed before the clue came. **BERT** is a model that reads both sides of a word at once, in every step of its work. This page tells the whole story of the paper, from this small puzzle to the limits. You need no other page to follow it.

## The paper in five sentences

1. Take a very large amount of plain text, hide some of its words, and train one network to guess them from both sides.
2. Let the same network also judge whether one piece of text really follows another.
3. For each real task, take a copy of this network, add one small new layer, and train a little more.
4. In 2018 this gave the best known results on eleven language tasks.
5. Tests that remove one part at a time show that reading **both sides** matters most on four of five tasks.

## The problem: the next word gives itself away

A **language model** gives each possible word a chance. The usual one reads from left to right: it guesses word 2 from word 1, word 3 from words 1 and 2, and so on. It needs no labels, because the text itself holds the answers. So it can learn from billions of words.

But it sees only one side. We gave the sentence about the paycheck to two public models. GPT-2, which reads from the left, gave its best guess for the blank a chance of 0.033. BERT gave the word "bank" a chance of 0.901.

Why not simply let a left-to-right model look right as well? Because its exercise is "guess the next word", and then it would see the next word. It would not learn language. It would learn to copy. In a small test of ours, a model with two layers that could look both ways did exactly this. It found each answer through a neighbour that had already read it.

So the paper needs two things. In the network, every word must see both sides. And the exercise must hide the answer.

{{SCENE:pp_bt_sides|Each line is a word that the blank can read, and the tower is the chance of the best guess. With the left side only, it is 0.033. With both sides, "bank" gets 0.901. Switch the side on and off.}}

## Idea 1: text becomes a list of numbers

**The problem.** A network works with numbers, and it must know three things about each piece of text. Which piece is it? Which of two texts does it belong to? At which place does it stand?

**The idea.** The text is cut into known pieces, called **tokens**. Common words stay whole, and rare words are cut: "embeddings" becomes `em` `##bed` `##ding` `##s`. Two special tokens are added. `[CLS]` stands at the front, and its output will later speak for the whole input. `[SEP]` ends each text.

Each token then gets three learned lists of numbers, called **vectors**, and they are added:

$$
x = e_{\text{token}} + e_{\text{segment}} + e_{\text{position}}
$$

Here $$e_{\text{token}}$$ belongs to the piece, $$e_{\text{segment}}$$ says "first text" or "second text", and $$e_{\text{position}}$$ belongs to the place. In the smaller BERT, each vector has 768 numbers.

**A tiny example** with two numbers: $$(1, 0) + (0, 1) + (1, 1) = (2, 2)$$. If the same word stands at another place, only the third vector changes, and so does the sum.

{{FIG:p2_embed_sum|The real input for a pair of short texts. Each token gets a token vector, a segment vector (A or B) and a position vector. The three are added, number by number.}}

**What it changed.** One fixed format fits almost every task: one text, or two texts with a `[SEP]` between them. More in [how text becomes tokens](bert-how-text-becomes-tokens.md) and [three vectors in](bert-three-vectors-in-one-out.md).

## Idea 2: every word looks at every word

**The problem.** The vector of "bank" is the same for a river and for money. The words around it must change it.

**The idea.** BERT uses the **Transformer**, a network built on **attention**. Each word asks a question, and every word offers an answer. The better an answer fits, the more of it goes into the new vector:

$$
\text{new vectors} = \text{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right) V
$$

$$Q$$ holds the questions of all words, $$K$$ the labels on their answers, and $$V$$ the answers. $$QK^\top$$ scores each question against each label. $$d$$ is the length of a label, and the division keeps the scores small. **Softmax** turns scores into shares that add up to 1.

**A tiny example.** For one word, the scores after the division are 1 and 0. Then $$e^1 = 2.718$$ and $$e^0 = 1$$, so the shares are $$2.718 / 3.718 = 0.731$$ and $$0.269$$. With the answers $$(2, 0)$$ and $$(0, 4)$$, the new vector is $$0.731 \times (2, 0) + 0.269 \times (0, 4) = (1.462, 1.076)$$.

A left-to-right model such as GPT uses the same equation, but it sets every score to the right of a word to minus infinity. Those words get a share of 0. BERT blocks nothing. That is the whole difference in the network: one table of blocked scores.

One **layer** is attention, followed by a small network that works on each word alone. BERT stacks equal layers. The smaller model has 12 layers and 110 million weights. The larger one has 24 layers, vectors of 1,024 numbers, and 340 million weights.

**What it changed.** An older two-way model, ELMo, joined two one-way readers at the end. In BERT, both sides meet in every layer. More in [one mask apart](bert-one-mask-apart.md) and [inside one layer](bert-inside-one-layer.md).

## Idea 3: hide the word, then ask for it

**The problem.** Now every word sees both sides. So "guess the next word" is too easy.

**The idea.** Take the answer out of the input. BERT chooses 15% of the tokens and must name them. The simplest way is to put a third special token, `[MASK]`, in the place of each one. This is the **masked language model**. The chance for each hidden token should be high, so the loss is:

$$
L_{\text{MLM}} = -\frac{1}{|M|} \sum_{i \in M} \ln p(x_i \mid \text{the damaged text})
$$

$$M$$ is the set of chosen places, and $$|M|$$ is their number. $$x_i$$ is the true token at place $$i$$, and $$p$$ is the chance that the model gives it. The minus sign makes a small chance costly.

**A tiny example.** Two hidden words get the chances 0.9 and 0.5. The losses are $$0.105$$ and $$0.693$$, and their mean is $$0.399$$. If the second chance rises to 0.8, the mean falls to $$0.164$$.

There is one more trap. In real use, no text contains `[MASK]`. A model could learn to work only at that sign and be careless everywhere else. So the chosen tokens are treated in three ways:

- 80% become `[MASK]`;
- 10% become a random token;
- 10% stay as they are, and the model must still name them.

The model cannot know which tokens it will be asked for. So it must keep a good vector for all of them.

{{FIG:p3_8010|The 80/10/10 rule. Of all tokens, 15% are chosen. Most of them are hidden, some are replaced, and some stay. Only chosen tokens have a loss.}}

**What it changed.** A deep network can now learn from both sides. The price is that 85% of the tokens give no lesson. More in [hide the words you predict](part-3-pre-training.md) and [the 80/10/10 rule](bert-the-80-10-10-rule.md).

## Idea 4: does text B follow text A?

**The problem.** Many tasks are about two texts: a question and a page, or a claim and its proof. Guessing single words does not train this directly.

**The idea.** In half of the examples, text B is the real next piece after text A. In the other half, it is a random piece. The output at `[CLS]`, called $$C$$, must say which. This is **next sentence prediction**. Its loss is added to the first one:

$$
L = L_{\text{MLM}} + L_{\text{NSP}}
$$

**A tiny example.** The two scores are 2 for "follows" and 0 for "random". Softmax gives $$7.389 / 8.389 = 0.881$$. If B really follows, this loss is $$-\ln 0.881 = 0.127$$. With a word loss of $$0.399$$, the sum is $$0.526$$.

**What it changed.** Less than one may expect. The trained model is right in 97% to 98% of the cases. But in the paper's own test, the task helps one of five tasks much (3.5 points) and the others by 0.6 points or less. Later work dropped it. More in [next sentence prediction](bert-next-sentence-prediction.md).

## Idea 5: learn once, from very much text

**The problem.** Labelled examples are rare. Plain text is not.

**The idea.** BERT learns its two exercises from books (800 million words) and from the English Wikipedia (2,500 million words). Each step uses 256 text pairs, and there are 1,000,000 steps. This is the **pre-training**. It took 4 days, on 16 special chips for the small model and on 64 for the large one.

There is a trick about length. Attention compares each token with each token, so the work grows with the square. A text of 512 tokens has $$512^2 / 128^2 = 16$$ times as many pairs as one of 128. So 90% of the steps use 128 tokens. Only the last 10% use 512, and they teach the vectors of the far places.

**What it changed.** This costly step is done once, and the authors gave the result away. More in [the training run](bert-the-training-run.md).

## Idea 6: one small layer for each task

**The problem.** For a long time, a team built a new network for almost every task. Most of its weights had to learn from the few labelled examples. GPT had just shown a better way, and BERT takes it over.

**The idea.** Take a copy of the trained BERT and add one small layer. Then train **all** weights a little more on the labelled examples. This is **fine-tuning**. For a task with labels, the new layer is one matrix $$W$$ with a row for each label:

$$
P = \text{softmax}(C W^\top)
$$

**A tiny example.** Let $$C = (1, 2)$$, and let the rows of $$W$$ be $$(1, 1)$$ for "positive" and $$(0, 1)$$ for "negative". The scores are $$3$$ and $$2$$. The softmax gives $$0.731$$ and $$0.269$$, so the answer is "positive".

Other tasks read other outputs. To find an answer in a text, BERT uses two new vectors, $$S$$ and $$E$$. Let $$T_i$$ be BERT's output vector for token $$i$$. Its score as a start is $$S \cdot T_i$$: multiply the two lists number by number, and add up. The score of token $$j$$ as an end is $$E \cdot T_j$$. The answer is the span with the highest sum $$S \cdot T_i + E \cdot T_j$$, and the end may not stand before the start.

Say the start scores of three tokens are $$1, 4, 0$$ and the end scores are $$5, 2, 3$$. The highest sum is $$4 + 5 = 9$$, but that answer would end before it starts. The best legal one starts at token 2 and ends at token 3, with $$4 + 3 = 7$$.

{{FIG:p4_inputs|The input side of every task. One text or two texts go in, always in the same format.}}

**What it changed.** With two labels, $$W$$ has $$2 \times 768 = 1{,}536$$ numbers on the small BERT. The usual code adds one more number for each label, a **bias**, which makes 1,538. Fine-tuning takes minutes to hours, not days. More in [one model, many tasks](part-4-fine-tuning-and-results.md) and [finding the answer span](bert-finding-the-answer-span.md).

## Idea 7: take it apart, and measure

**The problem.** BERT changed many things at once. Which of them made it better?

**The idea.** Train it again without one part, and measure how far the score falls. This is an **ablation**.

SQuAD is a test with questions about a text. Its score, **F1**, goes from 0 to 100 and measures how well the words of the answer match the true answer. The full model has 88.5. Without next sentence prediction it has 87.9. If it also reads from the left only, it has 77.8.

**The sum:** the second task brings $$88.5 - 87.9 = 0.6$$ points, and the second direction $$87.9 - 77.8 = 10.1$$.

SQuAD shows the largest effect of the direction. On four of the five tasks tested, the direction matters more than the second task. QNLI asks if a sentence holds the answer to a question. There it is the other way round: 3.5 points for the second task, and 0.6 for the direction.

{{FIG:rks_result|Which part brings the gain? F1 on the SQuAD development set for BERT-base, from Table 5 of the paper. The axis starts at 70. A small two-way layer on top wins back a part of the loss, not all.}}

Three more tests complete the picture:

- **Size.** From 3 to 24 layers, every step up helped on all three tasks tried, even on one with 3,600 examples.
- **Frozen.** This task marks the names of people, places and organisations in a text. BERT does not change, and a new small network with two layers learns from its vectors. The score falls by just 0.3 points, from 96.4 to 96.1. The best input is the last four layers together.
- **Time and masks.** Steps 500,000 to 1,000,000 still add almost 1.0 point on one large task. The exact mix of 80/10/10 matters little after fine-tuning.

More in [which piece matters](part-5-ablations.md), [does size help](bert-does-size-help.md) and [frozen BERT](bert-frozen-features.md).

## The whole system in one drawing

Follow our sentence through it. The text is cut into tokens, and some are hidden. Three vectors are added for each token. Twelve equal layers mix both sides again and again.

In the long training, the outputs answer two questions: which words were hidden, and does B follow A? Then the two exercise layers go away. A small new layer takes their place, and the network learns your task.

{{FIG:rks_system|The whole system. Top: the input, with one word hidden. Middle: the sum of three vectors, and the stack of layers that reads both sides. Bottom left: the two exercises of the long training. Bottom right: the small new layer of a real task. The arrow in between is the copy.}}

## The results in one table

| Test | What it asks | Best before | BERT-large |
|---|---|---|---|
| GLUE | nine tasks with one or two texts, mean score | 72.8 | **80.5** |
| MultiNLI | does claim B follow from text A? | 82.1 | **86.7** |
| SQuAD v1.1 | where in the text is the answer? | 91.7 | **93.2** |
| SQuAD v2.0 | the same, or "no answer" | 78.0 | **83.1** |
| SWAG | which of four endings fits? | 78.0 | **86.3** |

All numbers are test scores from the paper. Read them with care:

- **93.2 is not one model.** It is seven BERT models together, and they also practised on a second set of questions. One such model has 91.8.
- **The gap to GPT has more than one cause.** BERT-large is about three times as large as GPT, and it read more text, in larger batches. The small BERT has GPT's size. The test without the second direction uses that size, the same text and the same batches, and still loses 10.1 points. So the direction matters, and not only the text.
- **A mean hides its parts.** The GLUE score mixes accuracies with other kinds of scores. It ranks models; it is not a percentage of right answers.
- **Small differences prove little.** The paper gives most numbers once, without a spread. In our own runs, the same small task gave 81.9% and 83.3% on two tries.

## What the paper does not show

- **Long texts.** BERT has 512 places. A longer text must be cut.
- **Writing.** BERT reads. It has no natural way to write a long answer word by word, as GPT does.
- **Two blanks at once.** Each hidden word is guessed alone. For "i flew from `[MASK]` `[MASK]` to london", the two best guesses in our test give "new town".
- **Sentence meaning.** Without fine-tuning, $$C$$ is not a good vector for a sentence. The paper says so itself.
- **The best recipe.** A later study, RoBERTa, trained the same design longer and on more text, without the second exercise. It got clearly better. So the paper did not show how good this design can be.

More in [what BERT cannot do](bert-what-it-cannot-do.md) and [after BERT](part-6-impact-and-summary.md).

> [!TAKEAWAYS] What to remember
> - The clue to a word may stand on either side. A left-to-right model never sees the clues on the right.
> - If a model may see everything, the answer must be taken **out** of the input. That is the masked language model.
> - Of the chosen 15%, 80% are hidden, 10% replaced and 10% kept, so that every vector stays useful.
> - **Pre-training** is long and done once. **Fine-tuning** is short, adds one small layer, and moves all weights.
> - In the paper's own test, the second direction is worth 10.1 points on SQuAD, and the second exercise 0.6.
> - Later work kept the idea and improved the training.

## Check yourself

<details><summary>Why can a model that sees both sides not practise "guess the next word"?</summary>

It would see the next word. It would learn to copy the answer and not to understand the text.

</details>

<details><summary>Two hidden words get the chances 0.5 and 0.25. What is the loss?</summary>

The losses are $$0.693$$ and $$1.386$$. Their mean is $$1.040$$.

</details>

<details><summary>Why do some chosen words stay unchanged?</summary>

In real use, all words are unchanged. If the model may be asked about such a word, it must keep a good vector for it.

</details>

<details><summary>What exactly is new in the network when BERT learns to sort reviews into two groups?</summary>

One matrix with two rows, and two bias numbers: 1,538 numbers on the small BERT. But all other weights are trained further as well.

</details>

<details><summary>Which test shows that BERT is not better than GPT only because of more text?</summary>

The model that reads from the left only, but has BERT's text and settings. It loses 10.1 points on SQuAD against the same model with both directions.

</details>

## Where to go next

- How do two models fill the same blank? [Why one direction is not enough](bert-why-one-direction-is-not-enough.md).
- How does attention work with real numbers? [Inside one layer](bert-inside-one-layer.md).
- What does each test of the paper show? [The GLUE exam](bert-the-glue-exam.md) and [reading the table](bert-reading-the-glue-table.md).
- What came before BERT? [Counting words, vectors and memory](background-before-and-after-bert.md).
- What came after it? [Today's encoders](bert-todays-encoders.md).

This page leaves out the full list of settings, the details of each data set, and the related work. They are in the parts.

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)
