---
title: "The Maths of Attention, 1: Scores and Softmax"
description: "The full path through the maths starts here: arrows that match, tables of numbers, and how scores become shares that add up to 1."
date: 2027-01-01
tags: [attention, maths, llm]
series: "Attention, From the Ground Up"
series_part: 99
motif: grid
accent: "#f2c14e"
---

Here is one line that runs inside almost every language model:

$$
\begin{gathered}
\text{Attention}(Q, K, V) \\[4pt]
= \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d}} + M\right) V
\end{gathered}
$$

Everything else in this section changes one piece of it. These six pages take the line apart, prove every piece, and put it together again. At the end you can derive how a whole attention layer learns, the bytes of a long chat, and the memory rule inside Qwen3-Next.

[Self-attention](attention-1-self-attention.md) tells the same story with a library and a cat. Here the cat comes back, and this time nothing is left without a proof.

{{SK:m_path|The six pages. Each one takes a piece of the line above and follows it to the end.}}

> [!TIP] The whole idea in one minute
> A **dot product** measures how well two arrows match. A table of dot products holds every match of a text. **Softmax** turns each row of that table into shares: all positive, with a sum of 1.
>
> Softmax is the slope of a smooth maximum. And its own slope has a short form, $$a_i(\delta_{ij} - a_j)$$: what one word gains, the others lose.

[One program](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part6_check.py) tests the equations of these six pages with numbers, and repeats the worked examples. It compares measured values with the saved results of the experiments.

## The symbols

One set of symbols serves all six pages. Letters that only one step needs are explained at that step. "Word" means token: a long word is often cut into several tokens, and every count here is a count of tokens. A single vector is a column. A matrix holds one word in each **row**, so row $$i$$ of $$Q$$ is the query $$q_i$$ laid flat, written $$q_i^\top$$.

| Symbol | Meaning | Shape |
|---|---|---|
| $$n$$, $$D$$ | words in the text; numbers in the vector of a word | |
| $$H$$, $$L$$ | heads in a layer; layers in the model | |
| $$d$$, $$d_v$$ | numbers in one key; numbers in one value | |
| $$i$$, $$j$$ | the word that asks; the word it looks at | |
| $$X$$ | the vectors that enter the layer | $$n \times D$$ |
| $$W_Q, W_K$$; $$W_V$$ | learned matrices of one head | $$D \times d$$; $$D \times d_v$$ |
| $$Q, K$$; $$V$$ | queries, keys; values | $$n \times d$$; $$n \times d_v$$ |
| $$G$$, entries $$s_{ij}$$ | the grid of scores | $$n \times n$$ |
| $$M$$ | the mask: 0 or $$-\infty$$ | $$n \times n$$ |
| $$A$$, entries $$a_{ij}$$ | the shares | $$n \times n$$ |
| $$Z = AV$$, rows $$z_i^\top$$ | the answer of one head | $$n \times d_v$$ |
| $$W_O$$; $$Y$$ | the matrix that joins the heads; the output | $$Hd_v \times D$$; $$n \times D$$ |
| $$S_t$$, $$\zeta_t$$ | the memory of linear attention and its total, on page 6 | $$d_v \times d$$; $$d$$ |

The first three matrices make the queries, the keys and the values:

$$
\begin{gathered}
Q = X W_Q, \\[6pt]
K = X W_K, \\[6pt]
V = X W_V
\end{gathered}
$$

## Dot product: how well two arrows match

Multiply two vectors number by number, and add up:

<!--EQ: Dot product | Scores how well one query matches one key.-->
$$
q \cdot k = q^\top k = \sum_{c=1}^{d} q_c\, k_c
$$

Here $$c$$ counts the numbers of the vectors. The **length** of a vector is the dot product with itself, under a root: $$\lVert k \rVert = \sqrt{k \cdot k}$$. That is the rule of Pythagoras. For $$k = (2, 2)$$ it gives $$\sqrt{8} = 2.83$$.

Why does a sum of products measure a match? Draw $$q$$ and $$k$$ as arrows from one point, with the angle $$\gamma$$ between them. The line that joins their tips is $$q - k$$. Get its squared length in two ways. First multiply out:

$$
\lVert q - k \rVert^2 = \lVert q \rVert^2 + \lVert k \rVert^2 - 2\, q \cdot k
$$

Then use the cosine rule of school geometry for the same triangle:

$$
\lVert q - k \rVert^2 = \lVert q \rVert^2 + \lVert k \rVert^2 - 2\, \lVert q \rVert \lVert k \rVert \cos\gamma
$$

Both lines are equal, so the last terms are equal:

$$
q \cdot k = \lVert q \rVert\, \lVert k \rVert \cos\gamma
$$

Take $$q = (1, 0)$$ and $$k = (2, 2)$$, with 45° between them. The sum says 1 × 2 + 0 × 2 = 2. The geometry says 1 × 2.83 × 0.707 = 2.

You can also see the score in the drawing. Drop a line from the tip of $$k$$ onto the line of $$q$$ at a right angle. This **shadow** of $$k$$ is $$\lVert k \rVert \cos\gamma$$ long. So the score is the length of $$q$$ times the shadow of $$k$$.

{{SCENE:attn_lab_dot|Set the angle of the key to 90° and watch the green shadow: it shrinks to nothing, and the score is 0. Past 90° the score falls below 0. Then make one arrow longer: the angle stays, but the score moves further away from 0. You can also drag the tips of the arrows.}}

Turn the key all the way round, and three places stand out:

{{SK:m_dot|In short: for arrows of fixed length, the same direction gives the largest score, a right angle gives 0, and opposite directions give a negative score.}}

## Matrices: many dot products at once

A matrix times a vector is a list of dot products, one for each row. So $$K q$$ compares one query with every key. A matrix times a matrix does it for many queries:

<!--EQ: Grid of scores | Compares every query with every key in one matrix product.-->
$$
G = \frac{QK^\top}{\sqrt{d}}, \qquad s_{ij} = \frac{q_i \cdot k_j}{\sqrt{d}}
$$

The $$^\top$$ turns the rows of $$K$$ into columns. Then row $$i$$ of $$Q$$ meets column $$j$$ of $$K^\top$$, which is the key $$k_j$$. The sizes must fit in the middle, and the middle disappears: $$(n \times d)(d \times n)$$ gives $$n \times n$$. Then $$(n \times n)(n \times d_v)$$ gives answers of $$n \times d_v$$.

The keys of our four words are the columns of the second matrix below: cat, sat, mat and it. Two queries, (2, 2, 0, 0) from "it" and (0, 1, 0, 2), give two rows:

$$
\begin{gathered}
QK^\top = \begin{pmatrix} 2 & 2 & 0 & 0 \\ 0 & 1 & 0 & 2 \end{pmatrix} \begin{pmatrix} 1 & 0 & 1 & 0 \\ 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & 0 \end{pmatrix} \\[6pt]
= \begin{pmatrix} 4 & 0 & 2 & 0 \\ 1 & 0 & 2 & 0 \end{pmatrix}
\end{gathered}
$$

With $$d = 4$$, divide by 2. The scores of "it" are (2, 0, 1, 0). [The next page](attention-maths-scaling-and-gradients.md) proves why the root is the right number.

{{SK:m_grid|In short: each cell of the grid is one row of Q times one column of the turned K.}}

(The same rule makes a query. Take the vector (1, 2) and a matrix with the rows (2, 0) and (0, 1). The product is 1 × (2, 0) + 2 × (0, 1) = (2, 2).)

## Softmax: from scores to shares

We want to mix values, so we need shares: none below 0, with a sum of 1. Scores are neither. Two steps repair that. A power of $$e$$ is always positive, and dividing by the total makes the sum 1:

<!--EQ: Softmax | Turns a row of scores into positive shares that add up to 1.-->
$$
a_j = \frac{e^{s_j}}{\sum_{l=1}^{n} e^{s_l}}
$$

The letter $$l$$ visits every word. For "it": $$e^2 + e^0 + e^1 + e^0$$ = 7.39 + 1 + 2.72 + 1 = 12.11. The shares are 0.61, 0.08, 0.22 and 0.08. (Printed numbers are rounded, so a sum can miss the last digit.)

Three facts follow at once.

**Only gaps count.** Add the same number $$b$$ to every score. Each power gets the factor $$e^b$$, above and below the line, and it cancels:

$$
\frac{e^{s_j + b}}{\sum_l e^{s_l + b}} = \frac{e^b\, e^{s_j}}{e^b \sum_l e^{s_l}} = a_j
$$

Programs use this. They subtract the largest score first, so that no power becomes too large for the computer.

**A gap is a ratio.** Divide two shares, and the total cancels: $$a_i / a_j = e^{s_i - s_j}$$. "Cat" is 1 point above "mat", so it gets $$e$$ = 2.72 times as much.

**No share is ever exactly 0**, unless a score is $$-\infty$$. (A computer with 16-bit numbers rounds very small ones to 0.)

Now mix the values with the shares. Cat has the value (10, 0), mat has (0, 10), and the others have (0, 0):

<!--EQ: Weighted mix | The answer for one word: every value, multiplied by its share.-->
$$
z_i = \sum_{j=1}^{n} a_{ij}\, v_j
$$

So $$z$$ = 0.61 × (10, 0) + 0.22 × (0, 10) = (6.1, 2.2).

### Temperature

Divide all scores by a number $$\tau > 0$$ before softmax:

$$
a_j(\tau) = \frac{e^{s_j/\tau}}{\sum_l e^{s_l/\tau}}
$$

| $$\tau$$ | cat (2) | sat (0) | mat (1) | it (0) |
|---|---|---|---|---|
| 0.5 | 0.85 | 0.02 | 0.12 | 0.02 |
| 1 | 0.61 | 0.08 | 0.22 | 0.08 |
| 4 | 0.33 | 0.20 | 0.26 | 0.20 |

A $$\tau$$ near 0 makes every gap huge, and the best word takes all (equal winners share it). A very large one makes the gaps vanish, and everybody gets the same. So dividing by $$\sqrt{d}$$ is nothing but a temperature.

{{SCENE:attn_lab_softmax|Press "All scores + 1" and watch the shares: they do not move, because only gaps count. Then set the temperature to 0.5 and to 4, and compare with the table. Last, raise the score of "mat" until it wins: the first number of the answer falls, and the second rises.}}

## Entropy: how spread the shares are

One number tells how undecided a list of shares is:

<!--EQ: Entropy | Measures how widely a list of shares is spread.-->
$$
\mathcal{H}(a) = -\sum_{j} a_j \ln a_j
$$

A share of 0 adds nothing to the sum. If one word has everything, $$\mathcal{H} = -1 \times \ln 1 = 0$$. With two equal shares it is $$\ln 2$$ = 0.69, and with $$n$$ equal shares it reaches its maximum, $$\ln n$$. So $$e^{\mathcal{H}}$$ counts words: this many *equal* shares would be just as spread. For the shares of "it", $$\mathcal{H}$$ is 1.0487, and $$e^{1.0487}$$ = 2.85. The head looks at four words as if it looked at almost three.

{{SCENE:attn_shares|The same idea for three words with the scores 2, 1 and 0. All lists of three shares lie on one flat triangle, because the three numbers add up to 1. A corner means that one word has everything, and the centre means equal shares. A low temperature puts softmax near a corner, where the head looks at about one word. A high one moves it to the centre, where it looks at almost three.}}

To compare two lists, a target $$p$$ and a guess $$a$$, use the **KL divergence**:

<!--EQ: KL divergence | Measures how badly one list of shares fits another.-->
$$
D_{\mathrm{KL}}(p \,\|\, a) = \sum_j p_j \ln \frac{p_j}{a_j}
$$

It is 0 when the lists are equal and positive otherwise. The proof needs one fact: $$\ln x \le x - 1$$, with equality only at $$x = 1$$. Put in $$x = a_j/p_j$$:

$$
\begin{gathered}
-D_{\mathrm{KL}}(p \,\|\, a) = \sum_j p_j \ln\frac{a_j}{p_j} \\[6pt]
\;\le\; \sum_j (a_j - p_j) \\[6pt]
\;\le\; 1 - 1 = 0
\end{gathered}
$$

(The sums run over the words with $$p_j > 0$$.) For $$p$$ = (0.5, 0.5) and $$a$$ = (0.25, 0.75) it is 0.5 × 0.693 − 0.5 × 0.405 = 0.144. The [scout of sparse attention](attention-maths-work-and-sparse.md) learns with it.

The grades of a language model come from the same family. Now the list runs over the vocabulary. The true next word is a target with one share of 1, so only $$-\ln p_t$$ is left. Here $$p_t$$ is the chance that the model gave to the word that really stood at place $$t$$. Average it over $$N$$ words:

$$
\begin{gathered}
\text{perplexity} = \exp\!\Big(\!-\frac{1}{N}\sum_{t=1}^{N} \ln p_t\Big), \\[6pt]
\text{bits} = -\frac{1}{N}\sum_{t=1}^{N} \log_2 p_t
\end{gathered}
$$

For the chances ½ and ⅛ that is (1 + 3) ÷ 2 = 2 bits for each word, and the perplexity is $$2^2 = 4$$. A guess among 4 equal words would get the same grade. (A model that writes bytes has the same formula over $$N$$ bytes, called **bits per byte**.)

## Softmax is the slope of a smooth maximum

Look at the logarithm of the total under the line:

<!--EQ: Smooth maximum | The log of the softmax total: a maximum without a corner.-->
$$
\operatorname{lse}(s) = \ln \sum_{l=1}^{n} e^{s_l}
$$

The name is short for log-sum-exp. The sum is at least its largest term and at most $$n$$ times that term. Take logarithms:

$$
\max_l s_l \;\le\; \operatorname{lse}(s) \;\le\; \max_l s_l + \ln n
$$

For (2, 0, 1, 0) it is $$\ln 12.11$$ = 2.49, between 2 and 2 + 1.39. So lse is a maximum with its corner rounded off. Now take its slope for one score. The slope of $$\ln u$$ is $$1/u$$ times the slope of $$u$$, and only one term contains $$s_j$$:

$$
\frac{\partial \operatorname{lse}}{\partial s_j} = \frac{1}{\sum_l e^{s_l}} \cdot e^{s_j} = a_j
$$

**Softmax is the slope of the smooth maximum.** A hard maximum would answer "only the best word counts". The smooth one answers with shares.

There is a second way to see it. Among all lists of shares $$u$$, which one collects a high average score and stays spread out? From softmax, $$\ln a_j = s_j - \operatorname{lse}(s)$$. Put that into the KL divergence of $$u$$ from $$a$$, and sort the terms:

$$
\sum_j u_j s_j + \mathcal{H}(u) = \operatorname{lse}(s) - D_{\mathrm{KL}}(u \,\|\, a)
$$

The right side is largest when the divergence is 0, so when $$u = a$$. Softmax gives the best sum of *score* and *spread*. That also explains the temperature: with $$\tau$$, the spread counts $$\tau$$ times. (And the slope below gets the factor $$1/\tau$$.)

## The slope of softmax

Training asks: if score $$j$$ rises a little, how does share $$i$$ move? Write $$a_i = e^{s_i}/T$$ with the total $$T$$. The slope of a fraction is (slope above × below − above × slope below) ÷ below². The slope of $$T$$ for $$s_j$$ is $$e^{s_j}$$.

If $$i = j$$, both parts of the fraction move:

$$
\begin{aligned}
\frac{\partial a_i}{\partial s_i} &= \frac{e^{s_i}\,T - e^{s_i} e^{s_i}}{T^2} \\[4pt]
&= a_i - a_i^2 = a_i(1 - a_i)
\end{aligned}
$$

If $$i \ne j$$, only the total moves:

$$
\frac{\partial a_i}{\partial s_j} = \frac{0 \cdot T - e^{s_i} e^{s_j}}{T^2} = -a_i\, a_j
$$

One line holds both, with $$\delta_{ij}$$ = 1 if $$i = j$$ and 0 otherwise:

<!--EQ: Slope of softmax | How much share i moves when score j moves.-->
$$
\begin{gathered}
J_{ij} = \frac{\partial a_i}{\partial s_j} = a_i(\delta_{ij} - a_j), \\[6pt]
J = \operatorname{diag}(a) - a\,a^\top
\end{gathered}
$$

$$J$$ is the **Jacobian**, the table of all slopes, and $$\operatorname{diag}(a)$$ has the shares on its diagonal. Take two words with the scores 1 and 0. The shares are 0.731 and 0.269, and 0.731 × 0.269 = 0.197. All four numbers:

$$
J = \begin{pmatrix} 0.197 & -0.197 \\ -0.197 & 0.197 \end{pmatrix}
$$

Push the first score up by 0.1. Its share grows by about 0.1 × 0.197 = 0.0197, and the second loses the same. (The exact change is 0.0192, because the slope changes on the way.)

{{SCENE:attn_lab_slope|Set the push to 2 and watch the two dots separate: a slope is exact only for a very small push. Then choose "Four words" and a push of 0.1, and read the table. What one share wins, the others lose, so both columns add up to 0.}}

Every row of $$J$$ adds up to 0: a push on all scores together moves nothing. For the four shares of "it", a push on "cat" has the slopes 0.238, −0.050, −0.137 and −0.050.

{{SK:m_jac|In short: push one score up, and its share takes from all the others. The gains and the losses cancel.}}

> [!PAPER] Gao, Pavel (2017), On the Properties of the Softmax Function · Section V · page 5, Proposition 2
> [![Proposition 2 of Gao and Pavel: the Jacobian of the softmax function is lambda times the diagonal matrix of softmax minus softmax times softmax transposed](/img/attention/papers/p6-softmax-gradient.png)](/img/attention/papers/p6-softmax-gradient.png)
>
> **What it says:** The Jacobian of softmax is $$\lambda(\operatorname{diag}(\sigma(z)) - \sigma(z)\sigma(z)^\top)$$. It is symmetric, it is never negative as a quadratic form, and it sends the vector of ones to 0.
>
> **What it means:**
>
> The paper writes $$\sigma(z)$$ for our shares $$a$$, and $$\lambda$$ for $$1/\tau$$. The last property is our "a push on all scores moves nothing". Because softmax is the slope of lse, its Jacobian is the curvature of lse.

## The mask: softmax over some of the words

A word must not look at the future, so the mask adds $$-\infty$$ to those scores, and $$e^{-\infty} = 0$$. With equal scores and two hidden words, (0, 0, −∞, −∞) becomes (0.5, 0.5, 0, 0). A score of 0 would not hide anything: it counts as $$e^0 = 1$$.

Two masks appear in this section, the causal one and the window of $$w$$ words:

$$
\begin{gathered}
M_{ij} = \begin{cases} 0 & 0 \le i - j \\ -\infty & \text{otherwise} \end{cases} \\[6pt]
M_{ij} = \begin{cases} 0 & 0 \le i - j < w \\ -\infty & \text{otherwise} \end{cases}
\end{gathered}
$$

With $$w = 3$$, word 7 sees words 5, 6 and 7. (The other pages write $$W$$ for the window. Here $$W$$ is taken.)

What does a mask do to the words that stay? Call the visible set $$\mathcal{S}$$. Divide the powers above and below by the *full* total, and the full shares $$a_j$$ appear:

<!--EQ: Masked softmax | Hiding words divides the remaining shares by what is left.-->
$$
a_j^{\text{masked}} = \frac{e^{s_j}}{\sum_{l \in \mathcal{S}} e^{s_l}} = \frac{a_j}{\sum_{l \in \mathcal{S}} a_l}, \qquad j \in \mathcal{S}
$$

(At least one word must be visible, or the total is 0.) Hide the second of the shares (0.2, 0.5, 0.3). The others become 0.2 ÷ 0.5 = 0.4 and 0.3 ÷ 0.5 = 0.6, twice as large. But hide a first word that held 0.9, and the rest is divided by 0.1: every other share becomes **10 times** larger. This one fraction explains why [a window can break a model](attention-3-sliding-window-sparse.md).

{{SK:m_mask|In short: a mask removes a share and scales up the rest. Removing a small share changes little. Removing 0.9 multiplies everything else by 10.}}

<details>
<summary>The older score of 2014, in the same symbols</summary>

Bahdanau, Cho and Bengio did not use a dot product. A small network compared the state $$q_i$$ of the writer with the note $$k_j$$ of a source word:

$$
s_{ij} = u^\top \tanh(W_1 q_i + W_2 k_j)
$$

Here $$u$$, $$W_1$$ and $$W_2$$ are learned, and tanh squeezes each number to between −1 and 1. Softmax and the mix are the same as above. In the original letters these are $$e_{ij} = v_a^\top \tanh(W_a s_{i-1} + U_a h_j)$$, the shares $$\alpha_{ij}$$ and the context $$c_i = \sum_j \alpha_{ij} h_j$$.

By hand: notes (1, 0) and (0, 1), a state of 0, $$W_2$$ that picks the first number, and $$u = 1$$. The scores are tanh(1) = 0.76 and 0. The shares are 0.68 and 0.32, so the context is (0.68, 0.32). [Where attention came from](attention-where-it-came-from.md) has the story.

</details>

## Summary

- A dot product is length × length × cosine. $$QK^\top$$ holds one for every pair of words.
- Softmax depends only on the gaps between scores. A gap of 1 is a factor of 2.72.
- Entropy measures the spread, and $$e^{\mathcal{H}}$$ turns it into a count of equal words.
- Softmax is the slope of the smooth maximum. Its own slope is $$a_i(\delta_{ij} - a_j)$$.
- A mask divides the remaining shares by what is left.

To meet vectors, sums and softmax more slowly, with other examples, read [the maths of DeepSeek from zero](deepseek-10-the-maths-from-zero.md).

**Next:** [why the scores are divided by √d, and how a whole layer learns](attention-maths-scaling-and-gradients.md).

## References

1. A. Vaswani et al. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
2. B. Gao, L. Pavel. [*On the Properties of the Softmax Function with Application in Game Theory and Reinforcement Learning*](https://arxiv.org/abs/1704.00805). 2017.
3. D. Bahdanau, K. Cho, Y. Bengio. [*Neural Machine Translation by Jointly Learning to Align and Translate*](https://arxiv.org/abs/1409.0473). 2014.

<!--PAGE
slug: attention-maths-scaling-and-gradients
title: "The Maths of Attention, 2: √d, and the Full Backward Pass"
description: "Why scores are divided by the root of d, and how one attention layer learns: every training signal, worked through by hand."
-->

Take a query and 64 keys, each with 1,024 random numbers from a bell curve. Nothing in them means anything. Yet softmax gives one key **95%** of the attention, on average. Divide the scores by $$\sqrt{1024} = 32$$ first, and the winner gets 11%.

That division decides how much of the training signal reaches the queries and keys. This page proves it, and then does what a training program does a few billion times: it sends a signal backwards through one attention layer, from the output to every matrix. It builds on [scores and softmax](attention-maths-scores-and-softmax.md) and uses the same symbols.

> [!TIP] The whole idea in one minute
> A score is a sum of $$d$$ products. Random sums spread like $$\sqrt{d}$$, so dividing by $$\sqrt{d}$$ keeps the spread at 1.
>
> Without it, softmax stands at its flat end, and its slope is almost 0. Then almost no signal passes back to the queries and keys.
>
> The backward pass itself needs two rules only: one for a product of matrices, and one for softmax. The signal for a score says: **was the value of this word better than the average of what you got?**

## How far a random sum spreads

The **mean** $$\mathbb{E}[u]$$ of a random number $$u$$ is its average. The **variance** is the average squared distance from the mean, and its root is the **spread**:

$$
\operatorname{Var}(u) = \mathbb{E}\big[(u - \mathbb{E}[u])^2\big]
$$

A number that is −1 or 1 with equal chance has mean 0 and variance 1. Assume that for every number in $$q$$ and $$k$$: mean 0, variance 1, and all of them independent. Independent means that one tells nothing about the other. Then the average of a product is the product of the averages, also for the squares. So one term of the score has

$$
\begin{aligned}
\mathbb{E}[q_c k_c] &= \mathbb{E}[q_c]\, \mathbb{E}[k_c] = 0 \\
\operatorname{Var}(q_c k_c) &= \mathbb{E}[q_c^2 k_c^2] = \mathbb{E}[q_c^2]\, \mathbb{E}[k_c^2] = 1
\end{aligned}
$$

Now add $$d$$ such terms $$t_1, \dots, t_d$$. The mean is 0, so the variance is the average of the squared sum. Multiply that square out:

$$
\mathbb{E}\Big[\Big(\sum_c t_c\Big)^2\Big] = \sum_c \mathbb{E}[t_c^2] + \sum_{c \ne c'} \underbrace{\mathbb{E}[t_c]\,\mathbb{E}[t_{c'}]}_{0}
$$

The mixed terms vanish, because positive and negative cases cancel. What is left are $$d$$ ones:

<!--EQ: Variance of a score | Why the spread of a dot product grows with the root of its length, for independent numbers with mean 0 and variance 1.-->
$$
\begin{gathered}
\operatorname{Var}(q \cdot k) = d, \\[6pt]
\text{spread} = \sqrt{d}, \\[6pt]
\operatorname{Var}\!\left(\frac{q \cdot k}{\sqrt{d}}\right) = \frac{d}{(\sqrt{d})^2} = 1
\end{gathered}
$$

The last step uses that a factor leaves the variance as its square. By hand: with $$d = 2$$ and numbers −1 or 1, the score is −2, 0, 0 or 2 with equal chance. The variance is (4 + 0 + 0 + 4) ÷ 4 = 2.

{{SK:m_walk|In short: a score is a walk of d random steps. Steps in both directions cancel in part, so four times as many steps end only twice as far away.}}

Measured with 10,000 random queries, 64 random keys each, and normal numbers of variance 1. The top share is the average over the queries:

| $$d$$ | Spread of the scores | Top share without ÷√d | Top share with ÷√d |
|---|---|---|---|
| 16 | 4.0 | 0.576 | 0.107 |
| 64 | 8.0 | 0.796 | 0.108 |
| 256 | 16.0 | 0.896 | 0.107 |
| 1,024 | 32.0 | 0.950 | 0.108 |

{{SCENE:attn_spread|The same 64 random keys twice. A bar is a score, and the size of a ball is the share of that key. On the left the bars grow with d, and one ball swallows almost all the others. On the right every score is divided by √d, and nothing changes from 16 numbers to 1,024.}}

The authors of the Transformer give this reason in a footnote:

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · Section 3.2.1 · page 4, footnote 4
> [![Footnote 4 of Attention Is All You Need: the dot product of two random vectors has mean 0 and variance d_k](/img/attention/papers/vaswani-footnote.png)](/img/attention/papers/vaswani-footnote.png)
>
> **What it says:** If the components of $$q$$ and $$k$$ are independent, with mean 0 and variance 1, the dot product "has mean 0 and variance $$d_k$$".
>
> **What it means:**
>
> This is the proof above, in one line. It holds for random vectors. In a trained model the numbers are no longer independent, so $$\sqrt{d}$$ is the right scale for the start of training, and the model adapts from there.

## What a large score does to the slope

The slope of a share is $$a(1 - a)$$. Take two words with a gap $$g$$ between their scores, and watch what the slope becomes:

| Gap $$g$$ | Larger share | Slope $$a(1-a)$$ |
|---|---|---|
| 1 | 0.731 | 0.197 |
| 4 | 0.982 | 0.018 |
| 16 | 0.9999999 | 0.0000001 |

A share of 0.5 has the slope 0.25, the largest possible. At 0.95 it is 0.0475, and at 0.999 it is 0.001. For a large gap the slope falls like $$e^{-g}$$. Every signal to the queries and keys must pass through this number, so it arrives as almost nothing.

{{SK:m_flat|In short: in the middle, softmax reacts to a small push. At the flat ends it does not, and nothing is learned there.}}

## What the training signal is

Training has one number to make smaller, the **loss** $$\mathcal{L}$$. For every matrix $$B$$ in the layer it needs the table of slopes $$\partial \mathcal{L} / \partial B$$. I write it with a bar:

$$
\bar{B}_{ij} = \frac{\partial \mathcal{L}}{\partial B_{ij}}
$$

$$\bar{B}$$ has the same shape as $$B$$. An entry of −2 says: raise this number by 0.01, and the loss falls by about 0.02. Training moves each weight a small step against its slope.

One rule does most of the work. Let $$C = AB$$, and suppose that $$\bar{C}$$ is known. The entry is $$C_{ij} = \sum_l A_{il} B_{lj}$$. So $$A_{il}$$ acts on every $$C_{ij}$$ of row $$i$$, each time with the factor $$B_{lj}$$. Add up these effects:

$$
\bar{A}_{il} = \sum_j \bar{C}_{ij}\, B_{lj}, \qquad \bar{B}_{lj} = \sum_i A_{il}\, \bar{C}_{ij}
$$

Both sums are matrix products:

<!--EQ: Backward through a product | Sends the training signal back through C = AB.-->
$$
\begin{gathered}
C = AB \quad\Longrightarrow\quad \\[6pt]
\bar{A} = \bar{C} B^\top, \qquad \bar{B} = A^\top \bar{C}
\end{gathered}
$$

The shapes help to remember the order: $$\bar{A}$$ must have the shape of $$A$$.

## The full backward pass

Forward, one head does this, and a last matrix gives the output:

$$
\begin{aligned}
Q &= XW_Q, \quad K = XW_K, \quad V = XW_V \\
G &= QK^\top/\sqrt{d}, \quad A = \operatorname{softmax}(G + M) \\
Z &= AV, \quad Y = ZW_O
\end{aligned}
$$

The rest of the model hands us $$\bar{Y}$$. Walk back, one line at a time.

**The output matrix.** $$Y = ZW_O$$ is a product, so

$$
\bar{W}_O = Z^\top \bar{Y}, \qquad \bar{Z} = \bar{Y} W_O^\top
$$

**The mix.** $$Z = AV$$ is a product too:

$$
\bar{V} = A^\top \bar{Z}, \qquad \bar{A} = \bar{Z} V^\top
$$

The entry $$\bar{A}_{ij} = \bar{z}_i \cdot v_j$$ says how much the loss would rise if word $$i$$ took more from word $$j$$.

**Softmax.** In row $$i$$, the score $$s_{ij}$$ moves every share $$a_{il}$$ of that row, by $$a_{il}(\delta_{lj} - a_{ij})$$. Add up the effects:

$$
\begin{aligned}
\bar{G}_{ij} &= \sum_l \bar{A}_{il}\, a_{il}(\delta_{lj} - a_{ij}) \\[4pt]
&= \bar{A}_{ij}\, a_{ij} - a_{ij} \sum_l a_{il} \bar{A}_{il}
\end{aligned}
$$

<!--EQ: Backward through softmax | The signal of a score: its share times how far its word is from the average.-->
$$
\bar{G}_{ij} = a_{ij}\Big(\bar{A}_{ij} - \sum_l a_{il}\, \bar{A}_{il}\Big)
$$

This is the heart of the page. The sum is the average of $$\bar{A}$$ over the row, weighted by the shares. A word with a better value than that average gets a push to a higher score, and a worse one gets a push down. The share is a factor of the push. So a score with a share of 0 gets no push, even if its value was perfect. (The scores share their matrices, so the real step is the sum of all pushes.)

**The scores.** $$G = QK^\top/\sqrt{d}$$ is a product with a factor:

$$
\bar{Q} = \frac{\bar{G} K}{\sqrt{d}}, \qquad \bar{K} = \frac{\bar{G}^\top Q}{\sqrt{d}}
$$

Each query moves along the keys that should have scored differently.

**The three matrices.** $$Q = XW_Q$$ and its two sisters are products with the same $$X$$:

$$
\begin{gathered}
\bar{W}_Q = X^\top \bar{Q}, \\[6pt]
\bar{W}_K = X^\top \bar{K}, \\[6pt]
\bar{W}_V = X^\top \bar{V}
\end{gathered}
$$

**The input.** $$X$$ feeds all three, so its three signals add up:

<!--EQ: Backward to the input | Collects the signal that the layer passes on to the layer below.-->
$$
\bar{X} = \bar{Q} W_Q^\top + \bar{K} W_K^\top + \bar{V} W_V^\top
$$

A real model also adds the input to the output, $$Y = X + ZW_O$$. (It also scales the vectors, which I leave out.) This adds one more term, $$\bar{Y}$$ itself. It passes back without any matrix, and that is one reason why deep models can be trained.

{{SK:m_chain|In short: the signal walks back over the same road. At each product it meets the other factor, turned on its side. K was already turned, so it stands upright here.}}

## The same by hand, with two words

Two words, two numbers each, one head, no mask, $$d = 2$$:

$$
\begin{gathered}
X = \begin{pmatrix} 1 & 0 \\ 1 & 1 \end{pmatrix} \quad W_Q = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix} \\[6pt]
W_K = \begin{pmatrix} 1 & 0 \\ -1 & 1 \end{pmatrix}
\end{gathered}
$$

$$
W_V = \begin{pmatrix} 2 & 0 \\ -2 & 4 \end{pmatrix} \quad
W_O = \begin{pmatrix} 1 & 0 \\ 1 & 1 \end{pmatrix}
$$

**Forward.** The products give

$$
\begin{gathered}
Q = \begin{pmatrix} 1 & 0 \\ 1 & 1 \end{pmatrix} \quad K = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix} \\[6pt]
V = \begin{pmatrix} 2 & 0 \\ 0 & 4 \end{pmatrix}
\end{gathered}
$$

$$K$$ changes nothing, so $$G = Q/\sqrt{2}$$. Row 1 has the scores 0.707 and 0, and softmax gives 0.670 and 0.330. Row 2 has two equal scores, so 0.5 and 0.5:

$$
\begin{gathered}
A = \begin{pmatrix} 0.670 & 0.330 \\ 0.5 & 0.5 \end{pmatrix} \\[6pt]
Z = \begin{pmatrix} 1.340 & 1.321 \\ 1 & 2 \end{pmatrix} \\[6pt]
Y = \begin{pmatrix} 2.660 & 1.321 \\ 3 & 2 \end{pmatrix}
\end{gathered}
$$

**Backward.** Let the loss be the first number of word 1 plus the second number of word 2: $$\mathcal{L}$$ = 2.660 + 2 = 4.660. Then $$\bar{Y}$$ has ones in these two places, and

$$
\begin{gathered}
\bar{Z} = \bar{Y}W_O^\top = \begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix} \\[6pt]
\bar{A} = \bar{Z}V^\top = \begin{pmatrix} 2 & 4 \\ 0 & 4 \end{pmatrix}
\end{gathered}
$$

Now softmax. In row 1 the average of 2 and 4, weighted by 0.670 and 0.330, is 2.660. So the signals are 0.670 × (2 − 2.660) = −0.442 and 0.330 × (4 − 2.660) = 0.442. In row 2 the average is 2, which gives −1 and 1:

$$
\bar{G} = \begin{pmatrix} -0.442 & 0.442 \\ -1 & 1 \end{pmatrix}
$$

We want a *smaller* loss, and the value of word 2 makes it large. So both rows say: look less at word 2. Divide by $$\sqrt{2}$$ and multiply on:

$$
\begin{gathered}
\bar{Q} = \begin{pmatrix} -0.313 & 0.313 \\ -0.707 & 0.707 \end{pmatrix} \\[6pt]
\bar{K} = \begin{pmatrix} -1.020 & -0.707 \\ 1.020 & 0.707 \end{pmatrix} \\[6pt]
\bar{V} = \begin{pmatrix} 0.670 & 1.170 \\ 0.330 & 0.830 \end{pmatrix}
\end{gathered}
$$

$$X^\top$$ adds both rows for the first line of each matrix, and takes the second row for the second line:

$$
\begin{gathered}
\bar{W}_Q = \begin{pmatrix} -1.020 & 1.020 \\ -0.707 & 0.707 \end{pmatrix} \\[6pt]
\bar{W}_K = \begin{pmatrix} 0 & 0 \\ 1.020 & 0.707 \end{pmatrix}
\end{gathered}
$$

$$
\begin{gathered}
\bar{W}_V = \begin{pmatrix} 1 & 2 \\ 0.330 & 0.830 \end{pmatrix} \\[6pt]
\bar{W}_O = \begin{pmatrix} 1.340 & 1 \\ 1.321 & 2 \end{pmatrix} \\[6pt]
\bar{X} = \begin{pmatrix} 0.007 & 3.965 \\ 0.973 & 3.055 \end{pmatrix}
\end{gathered}
$$

PyTorch's automatic slopes give the same eleven tables. And they work: move all four matrices by −0.01 times their slopes, and the loss falls from 4.660 to 4.473.

{{SCENE:attn_lab_backward|Press "One training step" and watch the loss and the shares: both words look less at word 2. Then start again and set the first factor to −1. In the first row, the signals of the scores and of the query change their sign. Last, let word 1 see only itself: the signal of its scores becomes 0.}}

Both values raise the loss, and still one score of each row goes up. What decides is the distance from the average:

{{SK:m_credit|In short: a score learns from the difference between its own value and the average. Here word 2 makes the loss larger, so its score goes down and the other goes up.}}

## The mask, many heads and shared keys

**The mask.** A hidden word has the share 0. The signal of its score has the share as a factor, so it is 0 too. In the example, word 1 may not see word 2. Then row 1 has the shares 1 and 0, and

$$
\bar{G} = \begin{pmatrix} 0 & 0 \\ -1 & 1 \end{pmatrix}
$$

The first word of every text has nothing to choose, so its query sends no signal. (The value of word 2 still gets one, from word 2 itself.)

**Many heads.** Each head has its own three matrices. The answers stand side by side, and $$W_O$$ joins them:

<!--EQ: Many heads | Runs several attentions side by side and joins them with one matrix.-->
$$
\begin{aligned}
Z_h &= \text{Attention}\big(XW_Q^{(h)},\, XW_K^{(h)}, \\
&\qquad XW_V^{(h)}\big) \\[4pt]
Y &= X + [\,Z_1 \;\, Z_2 \,\cdots\, Z_H\,]\, W_O
\end{aligned}
$$

If two heads return 2 and 3, and $$W_O$$ has the rows (1, 1) and (1, −1), the joined answer is 2 × (1, 1) + 3 × (1, −1) = (5, −1). A word with the vector (1, 2) leaves as (6, 1). Usually $$d = D/H$$: with 512 numbers and 8 heads, each head gets 64.

Backward, $$\bar{Y} W_O^\top$$ falls into $$H$$ blocks of columns, one $$\bar{Z}_h$$ for each head. Every head then runs the steps above alone, and the input collects everything:

$$
\begin{gathered}
\bar{X} = \bar{Y} + \sum_{h=1}^{H} \big( \bar{Q}_h W_Q^{(h)\top} \\[6pt]
+ \bar{K}_h W_K^{(h)\top} \\[6pt]
+ \bar{V}_h W_V^{(h)\top} \big)
\end{gathered}
$$

**Shared keys.** In [grouped-query attention](attention-gqa.md), several heads use one $$K$$ and one $$V$$. A matrix that is used several times gets the **sum** of the signals. So a shared key must please all heads of its group at once.

**A gate on the output.** Some models multiply the answer number by number with a gate between 0 and 1:

$$
\begin{gathered}
Z' = Z \odot \operatorname{sigmoid}(XW_\theta), \\[6pt]
\operatorname{sigmoid}(t) = \frac{1}{1 + e^{-t}}
\end{gathered}
$$

$$\odot$$ multiplies entry by entry, and $$W_\theta$$ is learned. An answer (4, −2) with the gates 0.95 and 0.05 becomes (3.8, −0.1). The sigmoid is softmax over the two scores $$t$$ and 0, so its slope is again $$a(1-a)$$. With $$T = XW_\theta$$ and $$a = \operatorname{sigmoid}(T)$$, the signals are

$$
\begin{gathered}
\bar{Z} = \bar{Z}' \odot a, \\[6pt]
\bar{T} = \bar{Z}' \odot Z \odot a \odot (1 - a)
\end{gathered}
$$

From there, the product rule goes on to $$\bar{W}_\theta = X^\top \bar{T}$$, and $$\bar{T}W_\theta^\top$$ is added to $$\bar{X}$$. For a signal $$\bar{Z}'$$ of (1, 1) in the example, $$\bar{T}$$ is (0.19, −0.095). A closed gate stops the signal as well as the answer. [Hybrid models](attention-hybrid-models.md) shows why this small part helps.

## Summary

- The dot product of two random vectors has variance $$d$$, if their numbers are independent with mean 0 and variance 1. Dividing by $$\sqrt{d}$$ brings it back to 1.
- Softmax has the slope $$a(1-a)$$. At a gap of 16 it is about 0.0000001, and queries and keys hardly learn.
- For $$C = AB$$: $$\bar{A} = \bar{C}B^\top$$ and $$\bar{B} = A^\top\bar{C}$$. All of the backward pass is this rule, plus softmax.
- A score learns from *value minus average*, multiplied by its share.
- A hidden score gets no signal. Shared matrices get the sum of all signals.

**Next:** apart from the mask, none of these equations knows the order of the words. [Position](attention-maths-position.md) adds it.

## References

1. A. Vaswani et al. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
2. Z. Qiu et al. [*Gated Attention for Large Language Models*](https://arxiv.org/abs/2505.06708). 2025.

<!--PAGE
slug: attention-maths-position
title: "The Maths of Attention, 3: Position"
description: "Waves, rotations and complex numbers: why turned arrows see only distances, and how the angles stretch for longer texts."
-->

Swap two earlier words in a text, and one attention step returns the same answer. The mix is a sum, and a sum has no order. Only the mask gives a small hint about order, so almost every model puts the position of a word into the numbers.

Most models now do it by turning arrows. One clock hand that turns 30° for each word is enough to see why it works. A real key of 128 numbers is 64 such hands. The fastest goes around once in 6.28 words. The slowest needs 54,410.

This page proves the whole chain: waves, turns, complex numbers, and the stretching that lets a model read longer texts. It uses the symbols of [the first maths page](attention-maths-scores-and-softmax.md). [RoPE](attention-rope.md) and its neighbours show the same ideas at work in models.

> [!TIP] The whole idea in one minute
> A pair of waves, sine and cosine, is a point on a circle. Walking along the text turns the point.
>
> **RoPE** turns the query and the key instead. A turn of both by the same angle leaves their dot product alone. So for a given query and key, only the **distance** between their places counts.
>
> Longer texts need slower turns. Interpolation, NTK and YaRN are three ways to slow them down.

## Waves: a shift is a turn

The first transformer added a position vector to each word, $$x_i = \text{word}_i + p_i$$, with $$D$$ numbers in each. So (0.8, −1.2) with the position vector (0.1, 0.5) becomes (0.9, −0.7). The position vector is made of waves. Pair number $$r$$ holds one sine and one cosine:

<!--EQ: Wave positions | Gives each place its own pattern of sines and cosines.-->
$$
\begin{gathered}
p_i^{(r)} = \begin{pmatrix} \sin \theta_r i \\ \cos \theta_r i \end{pmatrix}, \\[6pt]
\theta_r = \text{base}^{-2(r-1)/D}, \quad r = 1, \dots, \tfrac{D}{2}
\end{gathered}
$$

Here $$i$$ is the place in the text, $$\theta_r$$ is the angle for one step (in radians), and the base is 10,000. With $$\theta$$ = 30°, place 1 gets (0.5, 0.87) and place 3 gets (1, 0).

Why waves? Move $$m$$ places further. The addition rules of sine and cosine say

$$
\begin{aligned}
\sin\theta(i+m) &= \cos\theta m \,\sin\theta i \\
&\quad + \sin\theta m \,\cos\theta i \\[4pt]
\cos\theta(i+m) &= -\sin\theta m \,\sin\theta i \\
&\quad + \cos\theta m \,\cos\theta i
\end{aligned}
$$

As one matrix:

$$
p_{i+m}^{(r)} = \begin{pmatrix} \cos\theta_r m & \sin\theta_r m \\ -\sin\theta_r m & \cos\theta_r m \end{pmatrix} p_i^{(r)}
$$

Each pair has its own matrix of this kind. There is no $$i$$ in it. So "five places back" is the same operation everywhere in the text, and one learned matrix can do it. The match of two places also forgets where they are. For one pair, $$p_i \cdot p_j = \sin\theta i \sin\theta j + \cos\theta i\cos\theta j = \cos\theta(i - j)$$.

But the wave is *added* to the word, before the query and the key are made. In the score, words and places then mix:

$$
(\text{word}_i + p_i)^\top\, W_Q W_K^\top\, (\text{word}_j + p_j)
$$

Multiplied out, that has four terms, and two of them join a word with an absolute place. RoPE has no such terms.

## RoPE: turn the arrows

The matrix that turns an arrow by the angle $$\varphi$$, against the clock, is

$$
R(\varphi) = \begin{pmatrix} \cos\varphi & -\sin\varphi \\ \sin\varphi & \cos\varphi \end{pmatrix}
$$

Its columns show where (1, 0) and (0, 1) land. Three facts are enough.

**Two turns add their angles.** $$R(\varphi)R(\psi) = R(\varphi + \psi)$$. The addition rules above say so, entry by entry.

**Turning back is the transpose.** The cosine does not change for $$-\varphi$$ and the sine changes its sign. So $$R(-\varphi) = R(\varphi)^\top$$.

**Lengths stay.** $$R^\top R = R(-\varphi + \varphi) = I$$, the matrix that changes nothing. So $$\lVert Rx \rVert^2 = x^\top R^\top R x = \lVert x \rVert^2$$.

Now turn the query at place $$i$$ by $$\theta i$$ and the key at place $$j$$ by $$\theta j$$. Write $$R_i$$ for $$R(\theta i)$$. Their dot product, which is the score before the division by $$\sqrt{d}$$, is

<!--EQ: RoPE | Turns query and key by their places, so that only their distance is left.-->
$$
(R_i q) \cdot (R_j k) = q^\top R_i^\top R_j\, k = q^\top R_{j-i}\, k
$$

That is the proof: $$R_i^\top R_j$$ is a turn back by $$\theta i$$ and forward by $$\theta j$$. Only $$j - i$$ is left. (It has a sign: a key 2 places back and a key 2 places ahead can score differently.)

By hand, with 30° for each step and $$q = k = (1, 0)$$. The key at place 1 turns to (0.87, 0.5), and the query at place 3 turns to (0, 1). Their product is 0 × 0.87 + 1 × 0.5 = 0.5, which is cos 60°. At the places 9 and 7 it is 0.5 again.

{{SK:m_clock|In short: turn both hands by the same amount, and the angle between them stays. The score sees only that angle.}}

Now compute the score for every pair of places:

{{SCENE:attn_diagonal|The same query and the same key at 12 places each. A tower shows their score. With turned arrows, every diagonal has one height: the score knows only the distance. With added waves, the score at a distance of 2 lies anywhere between −0.23 and 3.23.}}

### The same proof with complex numbers

Write a pair $$(x_1, x_2)$$ as one complex number $$x_1 + \mathbf{i}\,x_2$$. The bold $$\mathbf{i}$$ is the number with $$\mathbf{i}^2 = -1$$, and not a place in the text. Euler's formula turns an angle into such a number:

$$
e^{\mathbf{i}\varphi} = \cos\varphi + \mathbf{i}\sin\varphi
$$

Multiply by it:

$$
\begin{aligned}
(x_1 + \mathbf{i}x_2)\, e^{\mathbf{i}\varphi} &= (x_1\cos\varphi - x_2\sin\varphi) \\[4pt]
&+ \mathbf{i}\,(x_1\sin\varphi + x_2\cos\varphi)
\end{aligned}
$$

These are the two rows of $$R(\varphi)$$. **To multiply by $$e^{\mathbf{i}\varphi}$$ is to turn.** And the dot product is a real part. With the conjugate $$\bar{k} = k_1 - \mathbf{i}k_2$$,

$$
\operatorname{Re}(q\,\bar{k}) = q_1 k_1 + q_2 k_2
$$

(On this page a bar means the conjugate, not a slope.) The conjugate of a turn is the turn back. So the RoPE score takes one line:

$$
\operatorname{Re}\!\big(q\,e^{\mathbf{i}\theta i}\; \overline{k\,e^{\mathbf{i}\theta j}}\big) = \operatorname{Re}\!\big(q\,\bar{k}\; e^{\mathbf{i}\theta(i-j)}\big)
$$

Multiply it out, with $$g = i - j$$ for the distance:

$$
(q_1 k_1 + q_2 k_2)\cos\theta g \;-\; (q_2 k_1 - q_1 k_2)\sin\theta g
$$

The first bracket is the plain dot product. The part with the sine knows who comes first: it changes its sign when the two words swap their places. By hand, with $$q = (2, 1)$$, $$k = (1, 3)$$, 30° for each step and a distance of 2: 5 × 0.5 − (−5) × 0.866 = 6.83.

{{SCENE:attn_lab_rope|Move the place of the query and the place of the key by the same number, for example to 9 and 7. The arrows turn, and the score stays 6.83. Then move only one of them, or swap the two places. Both ways to compute the score always agree.}}

> [!PAPER] Su et al. (2021), RoFormer · Section 3.2.1, A 2D case · page 4, Equation (12)
> [![Equation 12 of the RoFormer paper: query and key multiplied by a complex exponential of their position, and the score as the real part that contains only the distance m minus n](/img/attention/papers/p6-rope-complex.png)](/img/attention/papers/p6-rope-complex.png)
>
> **What it says:** In two dimensions, a solution is to multiply query and key by $$e^{im\theta}$$ and $$e^{in\theta}$$. The score is then the real part of a product that holds only $$m - n$$.
>
> **What it means:**
>
> The authors started from the wish, a score that knows only the distance. They solved for the function, and the turn came out. Their $$m$$ and $$n$$ are our places $$i$$ and $$j$$.

### Many hands, many speeds

One hand repeats itself after one round, so two far places can look the same. A key of $$d$$ numbers has $$d/2$$ pairs, and each pair gets its own speed, with the formula from above and $$d$$ in place of $$D$$. The turns act on separate pairs, and the dot product adds the pairs up. So the proof holds for all of them:

$$
\text{score} = \sum_{r=1}^{d/2} q^{(r)\top}\, R\big(\theta_r (j - i)\big)\, k^{(r)}
$$

The number of steps for one full round is the **wavelength**:

<!--EQ: Wavelength | After how many words one rotating pair repeats.-->
$$
\lambda_r = \frac{2\pi}{\theta_r} = 2\pi \cdot \text{base}^{2(r-1)/d}
$$

For $$d = 4$$ the angles are 1 and 0.01. Two words that are 100 places apart differ by 1 radian, or 57°, in the second pair. For $$d = 128$$:

| Base | Fastest pair | Slowest pair |
|---|---|---|
| 10,000 | 6.28 words | 54,410 words |
| 1,000,000 | 6.28 words | 5.06 million words |
| 1,000,000, angles ÷ 8 | 50.3 words | 40.5 million words |

For $$d = 128$$ and the base 10,000, the middle pair (number 33) needs 628 words. In a text of 131,072 words, the slowest pair of the first row goes around 2.4 times. The global layers of Gemma 3 use a base of 1,000,000, and its local layers keep 10,000. The last row is its 27B model, which also divides the angles by 8. (All pairs together never repeat exactly, so a wavelength is a guide and not a limit.)

{{SK:m_speeds|In short: the fast pairs tell neighbours apart. The slow pairs tell chapters apart.}}

## Longer texts: change the angles

Say that a model was trained on texts of $$n_0$$ words, and it must now read $$\kappa$$ times more. At distances above $$n_0$$, the slow pairs reach angles that the model has never seen. All three repairs make the angles smaller.

**Position interpolation** squeezes the places: place $$i$$ counts as $$i/\kappa$$. Only the product $$\theta_r i$$ appears in the score, so it is the same as smaller angles:

$$
\theta_r' = \frac{\theta_r}{\kappa}
$$

All angles are in the known range again. But the fast pairs slow down too, and neighbours become harder to tell apart.

**NTK-aware scaling** wants both ends right. The fastest pair must not change, and the slowest must become $$\kappa$$ times slower. Change only the base, by an unknown factor $$y$$. Pair $$r$$ then shrinks by $$y^{2(r-1)/d}$$. That is 1 for $$r = 1$$, as we want. For the last pair, $$r = d/2$$, we need $$y^{(d-2)/d} = \kappa$$. Solve for $$y$$:

$$
\begin{gathered}
\text{base}' = \text{base} \cdot \kappa^{d/(d-2)}, \\[6pt]
\theta_r' = \theta_r\, \kappa^{-2(r-1)/(d-2)}
\end{gathered}
$$

**YaRN** asks each pair how often it went around in training. The number of rounds is $$n_0/\lambda_r$$. A pair with many rounds has met angles all around the circle, so leave it alone. A pair with less than one round has not, so interpolate it. In between, blend:

<!--EQ: YaRN ramp | Slows the pairs that made few rounds in training, and leaves the fast ones alone.-->
$$
\begin{aligned}
\rho_r &= \operatorname{clip}\!\left(\frac{n_0/\lambda_r - 1}{32 - 1},\; 0,\; 1\right) \\
\theta_r' &= (1 - \rho_r)\,\frac{\theta_r}{\kappa} + \rho_r\,\theta_r
\end{aligned}
$$

Here clip cuts a number to between 0 and 1. The limits 1 and 32 are the paper's choice for Llama models. (Some programs draw the ramp over the number of the pair, which gives other values in the middle.) YaRN also multiplies all scores by a number that grows slowly with $$\kappa$$. That is a temperature a little below 1. It sharpens the shares, which a longer text spreads over more words:

$$
s_{ij}' = (0.1 \ln \kappa + 1)^2\; s_{ij}
$$

The paper gives the root, $$0.1 \ln\kappa + 1$$, as a factor for both query and key. For $$\kappa = 8$$ it is 1.208, so the scores grow by 1.46.

All three by hand, for $$d = 4$$, $$n_0$$ = 2,048 and $$\kappa = 4$$:

| | Pair 1 | Pair 2 |
|---|---|---|
| Trained | 1 | 0.01 |
| Interpolation | 0.25 | 0.0025 |
| NTK, base 160,000 | 1 | 0.0025 |
| Rounds in training | 326 | 3.26 |
| Ramp $$\rho_r$$ | 1 | 0.073 |
| YaRN | 1 | 0.00305 |

{{SCENE:attn_lab_stretch|The start is pair 2 of the table. Change the trained length, and watch the rounds and the ramp: with 32,768 words, pair 2 makes more than 32 rounds and keeps its speed. Then take 128 numbers, and see which pairs each method slows down.}}

For $$d = 128$$ and the same $$n_0$$, YaRN leaves 17 of the 64 pairs alone, blends 24, and stretches 23 fully. Angles in the known range do not yet make a model that reads long texts well. [Longer than it was trained for](attention-longer-than-trained.md) measures the difference, before and after some training.

{{SK:m_ramp|In short: interpolation slows every pair. YaRN slows only those that did not go around often enough in training.}}

## ALiBi: a price for distance

Another way leaves the arrows alone and takes points off each score. With a slope $$\mu_h$$, different for each head:

$$
s_{ij}' = s_{ij} - \mu_h (i - j)
$$

What happens to the shares? A minus in the power becomes a factor:

<!--EQ: ALiBi | Turns a penalty on the score into a fading factor on the share.-->
$$
\begin{gathered}
a_{ij}' = \frac{e^{s_{ij}}\, e^{-\mu_h (i-j)}}{\sum_{l \le i} e^{s_{il}}\, e^{-\mu_h (i-l)}} \\[6pt]
= \frac{a_{ij}\, e^{-\mu_h(i-j)}}{\sum_{l \le i} a_{il}\, e^{-\mu_h(i-l)}}
\end{gathered}
$$

For the second step, divide above and below by the old total. So every share fades by the same factor for each word of distance, and then the row is divided by its new sum.

By hand, with equal scores, $$\mu = \tfrac12$$ and the distances 0, 1, 2. The factors are 1, 0.607 and 0.368, with the sum 1.974. The shares are 0.506, 0.307 and 0.186. The factor halves every $$\ln 2/\mu$$ = 1.39 words.

With 8 heads the paper uses the slopes ½, ¼, and so on to 1/256. The last head halves only every 177 words. So some heads look near, and some look far.

{{SK:m_alibi|In short: a straight line taken off the scores becomes a curve that fades on the shares.}}

## The clash with a compressed key

[Multi-head latent attention](attention-mla.md) stores a short note $$c_j$$ for each word, and opens it with a matrix: $$k_j = W_{UK}^\top c_j$$. Without positions, the matrix can move to the query:

$$
q_i \cdot (W_{UK}^\top c_j) = (W_{UK}\, q_i) \cdot c_j
$$

The query changes once and meets all closed notes. Now put the two turns in:

$$
\begin{gathered}
s_{ij}\sqrt{d} = (R_i q_i) \cdot (R_j W_{UK}^\top c_j) \\[6pt]
= \underbrace{q_i^\top R_i^\top R_j W_{UK}^\top}_{\text{new for every } j}\, c_j
\end{gathered}
$$

$$R_j$$ stands between the query and the matrix. Move both to the query, and it becomes $$W_{UK} R_j^\top R_i\, q_i$$. That contains $$j$$, so the query needs a new change for each stored word. The notes are still small, but the shortcut is gone.

The way out is to split the score. The note carries the content without any turn. A small key $$k_j^R$$ with $$d_r$$ numbers carries the place, and a small query $$q_i^R$$ meets it:

<!--EQ: Score with a separate position key | Adds a content part without position and a small part with it.-->
$$
\begin{gathered}
s_{ij} = \frac{(W_{UK}\, q_i) \cdot c_j \;+\; q_i^R \cdot k_j^R}{\sqrt{d + d_r}}, \\[6pt]
\begin{aligned} q_i^R &= R_i\, W_{QR}^\top x_i \\ k_j^R &= R_j\, W_{KR}^\top x_j \end{aligned}
\end{gathered}
$$

$$W_{QR}$$ and $$W_{KR}$$ are learned. (DeepSeek's code also makes the query from a compressed vector and scales the note before use. Both are left out here.) The root counts the numbers of the rebuilt key, 128 + 64 = 192 in DeepSeek-V3, because the closed form gives the same score as the open one.

By hand: the changed query (1, 3) meets the notes (2, 1) and (0, 3), which gives 5 and 9. Let the position part be 1 for both, and $$d = d_r = 2$$. The scores are 6 ÷ 2 = 3 and 10 ÷ 2 = 5, and the shares are 0.12 and 0.88. The mixed note is (0.24, 2.76). Open it once with the rows (1) and (2): 0.24 + 5.52 = 5.76.

{{SK:m_clash|In short: the turn sits between the query and the matrix, so the matrix cannot pass once for all words. A second small key takes the turn away from the note.}}

## Summary

- A shift of a wave pair is a fixed turn. That makes distances easy to learn.
- RoPE turns query and key. $$R_i^\top R_j = R_{j-i}$$, so of the two places the score keeps only the difference.
- To multiply by $$e^{\mathbf{i}\varphi}$$ is to turn, and that gives the proof in one line.
- Interpolation, NTK and YaRN all make the angles smaller. They differ in *which* pairs they slow down.
- ALiBi multiplies each share by $$e^{-\mu \cdot \text{distance}}$$, and then divides by the new sum.
- A turn in the middle blocks the shortcut of MLA, so position gets its own key.

**Next:** what all these keys and values cost to keep, and why a short note can be enough: [memory and low rank](attention-maths-memory-and-compute.md).

## References

1. A. Vaswani et al. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
2. J. Su et al. [*RoFormer: Enhanced Transformer with Rotary Position Embedding*](https://arxiv.org/abs/2104.09864). 2021.
3. S. Chen et al. [*Extending Context Window of Large Language Models via Positional Interpolation*](https://arxiv.org/abs/2306.15595). 2023.
4. B. Peng et al. [*YaRN: Efficient Context Window Extension of Large Language Models*](https://arxiv.org/abs/2309.00071). 2023.
5. O. Press, N. Smith, M. Lewis. [*Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation*](https://arxiv.org/abs/2108.12409). 2021.
6. Gemma Team. [*Gemma 3 Technical Report*](https://arxiv.org/abs/2503.19786). 2025.
7. DeepSeek-AI. [*DeepSeek-V2*](https://arxiv.org/abs/2405.04434). 2024.

<!--PAGE
slug: attention-maths-memory-and-compute
title: "The Maths of Attention, 4: Memory and Low Rank"
description: "Count every byte that a word leaves behind, and prove why sharing and compressing keys and values can work."
-->

GPT-2 writes **1,536 numbers** into memory for each word, in every layer: the keys and the values of 12 heads. I squeezed them into 768 numbers and rebuilt them, and the perplexity stayed at 40.0. With 512 numbers, a third, it went to 42.2, without any new training.

So half of those numbers say nothing new. This page counts what a word costs in every design of this section, and then proves why a short note can stand in for a long list. It uses the symbols of [the first maths page](attention-maths-scores-and-softmax.md).

> [!TIP] The whole idea in one minute
> The bytes of a cache are a product: layers × numbers for each word × bytes for each number × words kept. Every design makes one factor smaller.
>
> Heads can **share** keys and values. Or a layer can store one **note**, from which every head rebuilds its own. A note loses little when the table of keys and values has a **low rank**: a few directions hold almost all of it.
>
> And the keys need not be rebuilt. The matrix moves to the query instead.

## One formula for every cache

While a model writes, each layer keeps something for the words it has read. Add up what the layers keep:

<!--EQ: Size of a cache | One formula for the memory of every design.-->
$$
\begin{aligned}
\text{bytes} &= b \sum_{\text{layers}} \big( \text{numbers for each word} \\[4pt]
&\qquad \times \text{words kept} \\[4pt]
&\qquad + \text{fixed state} \big)
\end{aligned}
$$

$$b$$ is the bytes for each number, usually 2. The fixed state is 0 for everything but a linear memory. Only the bracket differs from design to design:

| Design | Numbers for each word | Words kept |
|---|---|---|
| Every head its own (MHA) | $$H(d + d_v)$$, usually $$2Hd$$ | $$n$$ |
| One pair for all heads (MQA) | $$d + d_v$$, usually $$2d$$ | $$n$$ |
| Groups of heads (GQA) | $$H_{kv}(d + d_v)$$, usually $$2H_{kv}\,d$$ | $$n$$ |
| One note and a position key (MLA) | $$d_c + d_r$$ | $$n$$ |
| Window of $$w$$ words | as in its design | $$\min(n, w)$$ |
| First $$f$$ words and a window | as in its design | $$\min(n, f + w)$$ |
| Linear memory | 0, but a fixed state of $$H d\, d_v$$ | 0 |

$$H_{kv}$$ counts the key/value heads, $$d_c$$ is the length of the note and $$d_r$$ that of its position key. The 2 stands for one key and one value, as long as both have $$d$$ numbers. The formulas below assume that.

A toy with 1 layer, 8 heads, $$d = 4$$ and $$b = 2$$ stores 2 × 8 × 4 × 2 = 128 bytes for each word. With 2 pairs it stores 32, and with one pair 16. Real models, each at 2 bytes for a number:

| Model | Calculation | For each word |
|---|---|---|
| Llama 2 7B, MHA | 32 × (2 × 32 × 128) × 2 | 512 KiB |
| Llama 3.1 8B, GQA | 32 × (2 × 8 × 128) × 2 | 128 KiB |
| DeepSeek-V3, MLA | 61 × (512 + 64) × 2 | 68.6 KiB |
| Falcon 7B, MQA | 32 × (2 × 1 × 64) × 2 | 8 KiB |

{{SCENE:attn_lab_bytes|Load Llama 2 7B, set the heads from 32 to 8, and watch its cost for each word fall to that of Llama 3.1 8B. Then change only the text or the window. The cost of one word stays, and the total moves.}}

Without notes, DeepSeek-V3 would store a key of 128 + 64 and a value of 128 for each of its 128 heads. That is 61 × 128 × (192 + 128) × 2 = 4,997,120 bytes, or 4,880 KiB, 71 times more. Keep the shared position key only once, and it is 3,912 KiB, still 57 times more.

The DeepSeek-V2 paper compares in another way: how many groups of GQA cost as much as its notes? There $$d_c = 4d$$ and $$d_r = d/2$$. Set the two equal:

$$
\big(4 + \tfrac{1}{2}\big)\, d = 2\, H_{kv}\, d \quad\Longrightarrow\quad H_{kv} = 2.25
$$

{{SK:m_store|In short: what one word leaves behind in a toy layer with 8 heads, and the one factor that each design changes.}}

### Layers of different kinds

Layers can follow different rules. With $$L_g$$ layers that keep everything and $$L_w$$ layers with a window:

<!--EQ: Cache of mixed layers | Adds up layers that keep every word and layers that keep a window.-->
$$
\text{bytes} = 2 H_{kv}\, d\, b\, \big( L_g\, n + L_w \min(n, w) \big)
$$

A toy with 1 full layer, 5 window layers, $$w = 4$$ and 16 words keeps 16 + 5 × 4 = 36 words instead of 96. Gemma 3 27B has 10 full layers, 52 window layers with $$w$$ = 1,024, 16 pairs and $$d = 128$$. At 131,072 words it needs 10.4 GiB instead of 62.

For a long text, the first term wins. So the saving can never pass $$(L_g + L_w)/L_g$$ = 62 ÷ 10 = 6.2.

A hybrid model replaces the second term by a memory of fixed size:

$$
\text{bytes} = \underbrace{2 H_{kv}\, d\, n\, b\, L_g}_{\text{lists: grow}} + \underbrace{H\, d\, d_v\, b\, L_m}_{\text{memories: fixed}}
$$

$$L_m$$ counts the memory layers, and each kind of layer has its own $$d$$. Qwen3-Next at 262,144 words has 12 lists with 2 pairs of 256, which take 6 GiB. Its 36 memories with 32 heads of 128 × 128 take 36 MiB. (A short buffer for a small convolution adds about 2 MiB. I leave it out.) When is one list as large as one memory? Set them equal: 2,048 bytes × $$n$$ = 1 MiB, so at $$n$$ = 512 words.

A window can use its places in a circle: word $$i$$ goes to place $$i \bmod w$$. For $$w = 4$$, word 9 goes to place 1 and replaces word 5, which is no longer needed.

## Why the bytes set the speed

To write one word, a dense model reads its weights and the whole cache once from the large memory of the GPU. Memory delivers only so many bytes each second. So one step takes at least

<!--EQ: Time of one step | The least time to write a word when reading memory is the limit.-->
$$
t_{\text{step}} \ge \frac{\text{bytes of weights} + \text{bytes of cache}}{\text{bytes per second}}
$$

Llama 2 7B has about 14 GB of weights in 16-bit numbers. Thirty chats of 4,096 tokens add 64.4 GB. An H100 (the SXM version) reads at most 3,350 GB each second. So one step, which writes one token in every chat, takes at least 78.4 ÷ 3,350 = 0.023 seconds. 82% of the reading is cache.

## Sharing: the average is the closest stand-in

In GQA, head $$h$$ (counted from 0) asks with its own query and reads the pair of its group:

$$
\begin{gathered}
Z_h = \operatorname{softmax}\!\left(\frac{Q_h K_u^\top}{\sqrt{d}} + M\right) V_u, \\[6pt]
u = \lfloor h / g \rfloor, \quad g = \frac{H}{H_{kv}}
\end{gathered}
$$

The brackets $$\lfloor\,\rfloor$$ drop the remainder. With 8 heads and 2 pairs, $$g = 4$$: heads 0 to 3 read pair 0, and heads 4 to 7 read pair 1.

To turn a finished model into GQA, one matrix must replace the $$g$$ key matrices of a group. Which one is closest to all of them? Measure the sum of squared differences and set its slope to 0:

$$
\begin{gathered}
\frac{\partial}{\partial W} \sum_{h \in u} \lVert W - W_K^{(h)} \rVert^2 \\[4pt]
= 2\Big(g\,W - \sum_{h \in u} W_K^{(h)}\Big) = 0
\end{gathered}
$$

<!--EQ: Merging the heads of a group | The shared matrix that is closest to all the old ones.-->
$$
W_K^{\text{group}} = \frac{1}{g}\sum_{h \in u} W_K^{(h)}
$$

So the average of the GQA paper is the best start in this sense, and the same holds for the values. From 0.2 and 0.6 it makes 0.4. "Closest matrix" does not mean "same answers", and that is why the model needs some more training afterwards.

## Low rank: when a short note is enough

Put the keys and values of all heads of one word side by side, as one long row. Stack the rows of all words in one large matrix $$B$$. Perhaps $$B$$ is nearly a product of two thin matrices:

$$
\underbrace{B}_{n \times m} \approx \underbrace{C}_{n \times d_c}\; \underbrace{U}_{d_c \times m}
$$

$$m$$ is the count of all keys and values of a word. Row $$j$$ of $$C$$ is the note $$c_j$$, and $$U$$ is shared by all words. Only the notes grow with the text. The number of independent directions in a matrix is its **rank**, and a product through $$d_c$$ numbers has a rank of at most $$d_c$$.

{{SCENE:attn_rank|Each dot is a word with three numbers. Drop all dots onto the best plane, and two numbers say where each one is. Drop them onto the best line, and one number does. The red lines are what the note loses.}}

MLA builds its layer like that from the start, so there the product is exact. Both factors are learned: $$C = XW_{DKV}$$, and the blocks of $$U$$ are $$W_{UK}^{(h)}$$ and $$W_{UV}^{(h)}$$, one pair for each head. Without the position key and a scaling step of the real code:

<!--EQ: Notes of MLA | One short note for each word, from which every head makes its key and its value.-->
$$
\begin{gathered}
c_j = W_{DKV}^\top x_j, \\[6pt]
k_j^{(h)} = W_{UK}^{(h)\top} c_j, \\[6pt]
v_j^{(h)} = W_{UV}^{(h)\top} c_j
\end{gathered}
$$

The note (2, 1) gives the key (3, 1) through the rows (1, 0) and (1, 1), and the key (2, 2) through the rows (0, 1) and (2, 0). One note, two keys.

### The best note, by hand

How good can a product of thin matrices be? Take two words with two numbers each:

$$
B = \begin{pmatrix} 3 & 0 \\ 4 & 5 \end{pmatrix}
$$

We want one direction $$v$$ of length 1, and for each word one number: how far its row reaches along $$v$$. These numbers are $$Bv$$. What is kept is $$\lVert Bv \rVert^2 = v^\top (B^\top B)\, v$$, and it should be large. So look for the directions that $$B^\top B$$ only stretches:

$$
\begin{gathered}
B^\top B = \begin{pmatrix} 25 & 20 \\ 20 & 25 \end{pmatrix}, \\[6pt]
B^\top B \begin{pmatrix} 1 \\ 1 \end{pmatrix} = 45 \begin{pmatrix} 1 \\ 1 \end{pmatrix}, \\[6pt]
B^\top B \begin{pmatrix} 1 \\ -1 \end{pmatrix} = 5 \begin{pmatrix} 1 \\ -1 \end{pmatrix}
\end{gathered}
$$

The two directions stand at a right angle. Scale both to length 1. Then any direction is $$a$$ times the first plus $$c$$ times the second, with $$a^2 + c^2 = 1$$, and it keeps $$45a^2 + 5c^2$$. That is largest for $$a = 1$$. So the best is $$v = (1, 1)/\sqrt{2}$$. The notes are $$Bv = (3, 9)/\sqrt{2}$$, and the rebuilt matrix is

$$
(Bv)\,v^\top = \begin{pmatrix} 1.5 & 1.5 \\ 4.5 & 4.5 \end{pmatrix}
$$

The difference from $$B$$ has the squares 1.5² + 1.5² + 0.5² + 0.5² = 5, exactly the part of the second direction. The note keeps 45 of 50, or 90%.

{{SK:m_svd|In short: two words as two points. Both lie near one line, so one number for each word, its place on the line, says almost everything.}}

This is the **singular value decomposition**, and it works for every matrix:

<!--EQ: Singular value decomposition | Sorts a matrix into directions, from the most important to the least.-->
$$
B = \sum_{r} \sigma_r\, u_r v_r^\top, \qquad \sigma_1 \ge \sigma_2 \ge \dots \ge 0
$$

The $$v_r$$ are directions at right angles. $$\sigma_r u_r = Bv_r$$ holds the notes along $$v_r$$, where $$u_r$$ has length 1. And $$\sigma_r^2$$ is the part that this direction holds. Here $$\sigma_1^2 = 45$$ and $$\sigma_2^2 = 5$$. Call $$B_{d_c}$$ the sum of the first $$d_c$$ terms. The sum of all squared errors is

$$
\lVert B - B_{d_c} \rVert^2 = \sum_{r > d_c} \sigma_r^2
$$

The theorem of Eckart and Young (1936) says that no other matrix of rank $$d_c$$ does better. A learned note can be worse than that, for example when it was fitted to other texts. So notes lose little when the $$\sigma_r$$ fall quickly.

### Do they fall quickly in a real model?

I measured it in GPT-2 small. In each layer, a word of 768 numbers becomes 1,536 numbers of keys and values. The best directions come from 16,384 tokens of *The Adventures of Sherlock Holmes*. Then the model read 8,192 tokens of *Pride and Prejudice*, in 8 blocks of 1,024. Every row was replaced by its note and opened again, in all 12 layers at once. (Before the cut I subtract the average row, and add it again afterwards.)

{{FIG:p6_lowrank|Perplexity of GPT-2 when the keys and values of each word pass through a short note. Lower is better. The flat line is the untouched model.}}

| Numbers in the note | 64 | 128 | 256 | 512 | 768 | all 1,536 |
|---|---|---|---|---|---|---|
| Squared size kept (first book) | 86.8% | 92.1% | 96.6% | 99.5% | 100% | 100% |
| Perplexity | 100.7 | 75.9 | 48.1 | 42.2 | 40.0 | 40.0 |

With 768 the perplexity is the same in the first four decimals, and the algebra says why. All keys and values are made from one vector of 768 numbers by one matrix, plus a constant. So whatever the text is, they lie in the same 768 directions.

With 512 numbers the loss is small, and with 64 it is large, although 87% of the squared size is still there. **A small error in the numbers is not always a small error in the answers.**

This model was never trained for notes. DeepSeek-V3 is trained with them from the start, so it can learn to put what matters into its 512 numbers. The same step works on finished models, with some training after it:

> [!PAPER] Meng et al. (2025), TransMLA: MLA Is All You Need · Abstract · page 1
> [![The abstract of the TransMLA paper, highlighting the compression of 93 percent of the KV cache in LLaMA-2-7B while maintaining meaningful output](/img/attention/papers/p6-transmla.png)](/img/attention/papers/p6-transmla.png)
>
> **What it says:** "By compressing 93% of the KV cache in LLaMA-2-7B", the abstract reports a 10.6 times speedup with 8K tokens of context "while maintaining meaningful output". After fine-tuning on 6 billion tokens, the model recovers comparable results on several tests.
>
> **What it means:**
>
> They take a finished model, find the main directions of its keys and values, and rewrite it in the form of MLA. "Meaningful output" is a weaker claim than "the same output". As in my test, the cut alone hurts, and training repairs it. The speedup depends on the GPU, too. Table 4 of the paper gives 833 against 86 tokens each second on the smallest of three GPUs, which is 9.7 times. On the other two it is 5.1 and 4.0 times.

## Never open the notes

If every head opened every note at every step, the arithmetic would eat the gain. But the score is a product of three factors, and the brackets can move:

<!--EQ: Absorption | Moves the opening matrix to the query, so the stored notes stay closed.-->
$$
q^\top \big(W_{UK}^\top c_j\big) = \big(W_{UK}\, q\big)^\top c_j
$$

By hand: $$q$$ = (1, 2), the note is (2, 1), and $$W_{UK}$$ has the rows (1, 0) and (1, 1). Left: the key is (3, 1), and the score is 1 × 3 + 2 × 1 = 5. Right: the changed query is (1, 1 + 2) = (1, 3), and 1 × 2 + 3 × 1 = 5.

The left side uses the matrix once for every stored word, and the right side once for the one new query. The values do the same:

$$
\sum_j a_j\, W_{UV}^\top c_j = W_{UV}^\top \Big(\sum_j a_j\, c_j\Big)
$$

Mix the closed notes first, then open the mix once. Half of (2, 1) and half of (0, 3) is (1, 2), and only this vector meets the matrix. The position key cannot take this road, and [the page on position](attention-maths-position.md#the-clash-with-a-compressed-key) proves why.

{{SK:m_absorb|In short: two places for the same matrix. On the left it works once for each stored word. On the right it works once.}}

It is not free. In DeepSeek-V3 each score now multiplies 512 + 64 = 576 numbers, and not 192. That is 3 times more arithmetic for 71 times less memory.

## Summary

- Cache = bytes per number × the sum over layers of (numbers for each word × words kept + fixed state). Only a linear memory has a fixed state.
- While a model writes, reading the weights and the cache sets a lower limit on the time.
- The average of a group is the matrix with the smallest squared distance to all of them.
- The best note of $$d_c$$ numbers is exact when the rank is at most $$d_c$$. Otherwise its squared error is the sum of the dropped $$\sigma_r^2$$.
- In GPT-2, a note of 768 numbers replaces 1,536 for free, and 512 numbers cost 2 points of perplexity.
- Absorption moves the matrix to the query. The result is the same, and the notes stay closed.

**Next:** memory was one bill. [The work](attention-maths-work-and-sparse.md) is the other.

<details>
<summary>Run it yourself</summary>

The measurement is [`code/attention/part6_lowrank.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part6_lowrank.py). It uses GPT-2 small in 32-bit numbers and the texts of two Project Gutenberg books ([1661](https://www.gutenberg.org/ebooks/1661), [1342](https://www.gutenberg.org/ebooks/1342)), which it expects in `~/.cache`.

</details>

## References

1. N. Shazeer. [*Fast Transformer Decoding: One Write-Head is All You Need*](https://arxiv.org/abs/1911.02150). 2019.
2. J. Ainslie et al. [*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*](https://arxiv.org/abs/2305.13245). EMNLP 2023.
3. DeepSeek-AI. [*DeepSeek-V2*](https://arxiv.org/abs/2405.04434). 2024.
4. C. Eckart, G. Young. [*The approximation of one matrix by another of lower rank*](https://doi.org/10.1007/BF02288367). Psychometrika, 1936.
5. F. Meng et al. [*TransMLA: MLA Is All You Need*](https://arxiv.org/abs/2502.07864). 2025.

<!--PAGE
slug: attention-maths-work-and-sparse
title: "The Maths of Attention, 5: Work, Windows and Blocks"
description: "Count every multiplication, find the text length from which skipping words pays, and split softmax into small blocks."
-->

A small helper chooses which 2,048 words a large attention may read. Count only the products of queries and keys. Then, for one new token, this pays above **2,304 tokens**, and the gain can never pass 9 times. Both numbers follow from two counts and one short equation.

This page does that kind of counting. How much arithmetic does attention need, what does a window save, when is it worth choosing words, and how can a program avoid writing down the grid at all? The bytes were the subject of [the page before](attention-maths-memory-and-compute.md), and the symbols are the same.

> [!TIP] The whole idea in one minute
> Reading a text of $$n$$ words makes $$1 + 2 + \dots + n = n(n+1)/2$$ pairs, in every head. That grows with the square of the length.
>
> A window turns the square into a line. A cheap scout still looks at every pair, but each look costs less. And softmax can be computed block by block, so the grid is never stored.

## The sum 1 + 2 + … + n

With a causal mask, word 1 looks at 1 word, word 2 at 2, and word $$n$$ at $$n$$. Write the sum twice, the second time backwards, and add the columns:

$$
\begin{gathered}
\begin{array}{r}
1 + 2 + \dots + n \\
n + (n-1) + \dots + 1
\end{array} \\[8pt]
\text{each of the } n \text{ columns gives } n + 1
\end{gathered}
$$

Two copies make $$n(n+1)$$, so one copy is half of that:

<!--EQ: Pairs of a whole text | How many comparisons one head makes to read n words.-->
$$
P(n) = 1 + 2 + \dots + n = \frac{n(n+1)}{2}
$$

For 8 words that is 36, and for 16 words 136, almost 4 times as many. At 131,072 words it is 8.59 billion.

{{SK:m_stairs|In short: two equal staircases fit together and make a rectangle. Half of the rectangle is the answer.}}

**A window of $$w$$ words.** The first $$w$$ rows still form a staircase. Each of the other $$n - w$$ rows has exactly $$w$$ cells:

<!--EQ: Pairs with a window | How many comparisons are left when each word sees only the last w.-->
$$
\begin{gathered}
P_w(n) = \frac{w(w+1)}{2} + (n - w)\,w, \\[6pt]
n \ge w
\end{gathered}
$$

With $$w = 3$$, 8 words need 6 + 15 = 21 pairs and 16 words need 6 + 39 = 45. At 131,072 words, a window of 1,024 needs 0.134 billion, 64 times fewer than without it.

{{SCENE:attn_stairs|The proof in cubes. A copy of the staircase turns upside down and fills the gap, so two staircases make one full rectangle. With the window, only a band of cubes stays.}}

**What can the last word still know?** In one layer it sees $$w$$ words, so the oldest one is $$w - 1$$ steps back. That word has read $$w - 1$$ steps further in the layer below. Each layer adds the same amount:

$$
\text{reach} = L\,(w - 1) + 1
$$

Three layers with $$w = 3$$ reach 7 words. The first Mistral 7B, with 32 layers and a window of 4,096, could reach 131,041 in theory. It was trained on far shorter texts.

## From pairs to multiplications

One pair costs $$d$$ multiplications for the score, and $$d_v$$ more to mix the value. Take $$d_v = d$$, and count the additions too: a pair costs about $$4d$$ operations in one head. So

$$
\begin{gathered}
\text{work}_{\text{full}} \approx 4d \cdot \frac{n^2}{2} = 2dn^2, \\[6pt]
\text{work}_{\text{window}} \approx 4dwn
\end{gathered}
$$

(The second form is for $$n$$ much larger than $$w$$.) With $$d = 4$$ and 8 words, all 36 pairs need 576 operations, and a window of 3 needs 336. With $$d = 128$$ and 131,072 words, it is 4.4 trillion against 69 billion.

In the classic layer, all heads together have $$Hd = D$$. Its four matrices each map $$D$$ numbers to $$D$$ numbers, for every word. Counted in multiplications, with the full square of pairs:

<!--EQ: Work of a layer | The multiplications to read a whole text, in two parts.-->
$$
\begin{gathered}
\text{layer, whole text} \approx \\[6pt]
\underbrace{2\,n^2 D}_{\text{scores and mix}} + \underbrace{4\,n D^2}_{\text{four matrices}}
\end{gathered}
$$

With shared keys, or with $$Hd \ne D$$, count $$n \times$$ (numbers in) × (numbers out) for each matrix. With $$D$$ = 512 and 1,000 words, the two parts are 1,024 and 1,049 million. With 2,000 words they are 4,096 and 2,097 million. They are equal at $$n = 2D$$: below that length the matrices cost more, and above it the pairs do. Code that skips the hidden half of the grid makes about half of the pairs, and the two meet at $$4D$$.

**One new word** needs one row only, because the older keys and values are stored:

$$
\text{layer, one step} \approx 2\,n D + 4\,D^2
$$

With 1,000 words and $$D$$ = 512 that is 1.02 + 1.05 million. This is the gain of the [KV cache](attention-2-mqa-gqa-mla.md): a step grows with $$n$$, and not with $$n^2$$.

**Mixed layers** add up. With $$L_g$$ full layers and $$L_w$$ window layers, one head in each makes $$L_g P(n) + L_w P_w(n)$$ pairs. For Gemma 3 27B at 131,072 words, that is 10 × 8.59 + 52 × 0.134 = 92.9 billion, against 532.6 billion. The ratio is 5.7.

{{SK:m_parts|In short: one layer has two bills. The one for pairs grows with the square of the text, so with the full grid it takes over at n = 2D.}}

## Sparse attention: a scout that ranks

[DeepSeek Sparse Attention](attention-sparse-attention-dsa.md) lets a small scout score every earlier word, and the large attention reads only the best $$k$$. The score of the scout is

<!--EQ: Score of the scout | A cheap number that ranks earlier words for the large attention.-->
$$
I_{tj} = \sum_{h=1}^{H^I} \omega_{t,h}\, \operatorname{ReLU}\big(q^I_{t,h} \cdot k^I_j\big)
$$

$$t$$ is the word that asks, $$j$$ an earlier word, and the $$^I$$ marks the small vectors of the scout. Each of its $$H^I$$ heads has a learned weight $$\omega$$ (the paper writes $$w$$), and $$\operatorname{ReLU}(u) = \max(0, u)$$.

By hand, with the weights 1 and 0.5 and these products in the two heads:

| Word | Head 1 | Head 2 | After ReLU | Score |
|---|---|---|---|---|
| A | 2 | −3 | 2 and 0 | 2 |
| B | −1 | 1 | 0 and 1 | 0.5 |
| C | 3 | 2 | 3 and 2 | 4 |

With $$k = 2$$, A and C are chosen: $$\mathcal{S}_t = \operatorname{Top-}k(I_{t,:})$$. Then the large attention runs on those two alone. That is the masked softmax of [the first maths page](attention-maths-scores-and-softmax.md#the-mask-softmax-over-some-of-the-words). Full shares of (0.2, 0.5, 0.3) become 0.4 for A and 0.6 for C:

$$
z_t = \sum_{j \in \mathcal{S}_t} \frac{e^{s_{tj}}}{\sum_{l \in \mathcal{S}_t} e^{s_{tl}}}\; v_j
$$

### How the scout learns

The choice itself has no slope: a word is in or out. So the scout gets a target of its own, the shares of the large attention, averaged over the $$H$$ heads:

$$
p_{tj} = \frac{\sum_h a^{(h)}_{tj}}{\sum_l \sum_h a^{(h)}_{tl}} = \frac{1}{H}\sum_h a^{(h)}_{tj}
$$

The two forms are equal, because the shares of each head add up to 1. Two heads with (0.8, 0.2) and (0.4, 0.6) give the target (0.6, 0.4). The loss is the KL divergence between this target and the softmax of the scout:

<!--EQ: Loss of the scout | Teaches the scout to rank words like the large attention does.-->
$$
\mathcal{L}^I = \sum_t D_{\mathrm{KL}}\big(p_{t,:} \,\big\|\, \operatorname{softmax}(I_{t,:})\big)
$$

The list after the colon holds all earlier words at first. In the second stage of training it holds only the chosen set $$\mathcal{S}_t$$, and both lists are divided by their new sums. For A and C, the target is (0.4, 0.6). The scout scores 2 and 4 give (0.12, 0.88), and the loss is 0.254. A simple test of the scout is the part of the real attention that it catches, $$\sum_{j \in \mathcal{S}_t} p_{tj}$$, with the target over all words. If the full shares are 0.5, 0.3 and 0.2, then A and C catch 0.7.

## From which length does it pay?

Count the multiplications for the scores. One pair costs $$c_L$$ in the large attention and $$c_S$$ in the scout. In DeepSeek-V3.2 the large one has 128 heads that meet stored entries of 576 numbers, so $$c_L$$ = 73,728. The scout has 64 heads with 128 numbers, so $$c_S$$ = 8,192. That is 9 times cheaper. (The weights $$\omega$$ and the mix of the values are not counted.)

**One new word.** Full attention costs $$c_L n$$. With the scout it is

<!--EQ: Cost of sparse attention | The work for one new word: a cheap look at all words, a full look at k.-->
$$
c_S\, n + c_L \min(n, k)
$$

For $$n \le k$$ nothing is left out, and the scout is only extra work. For $$n > k$$ it pays when $$c_S n + c_L k < c_L n$$. Solve for $$n$$:

<!--EQ: Where sparse attention pays | The text length above which the scout saves work.-->
$$
n > k \cdot \frac{c_L}{c_L - c_S} = 2048 \cdot \frac{9}{8} = 2304
$$

**A whole text.** Now every row counts, also the short early ones. The pairs that are left out form a staircase of $$n - k$$ rows, so the saving is $$c_L (n-k)(n-k+1)/2$$. The price is $$c_S\, n(n+1)/2$$. For long texts the +1 hardly matters. Leave it out and take roots on both sides:

$$
\begin{gathered}
\frac{n - k}{n} > \sqrt{\frac{c_S}{c_L}} = \frac{1}{3} \\[6pt]
\quad\Longrightarrow\quad n > 1.5\,k = 3072
\end{gathered}
$$

The +1 decides the last step. Counted exactly, the scout still costs more at 3,071 and less at 3,072.

**The limit.** For a very long text, $$c_L k$$ is small beside $$c_S n$$. The ratio goes to $$c_L/c_S$$ = 9 and never reaches it.

| Words $$n$$ | Full, one new word | With the scout | Gain |
|---|---|---|---|
| 1,000 | 73.7 million | 81.9 million | 0.9 |
| 2,304 | 169.9 million | 169.9 million | 1.0 |
| 131,072 | 9.66 billion | 1.22 billion | 7.9 |

{{SCENE:attn_lab_pays|Move the text from 2,304 words up to 131,072 and watch the gain climb towards 9, but never reach it. Then make the scout only 2 times cheaper, and see how much later it starts to pay.}}

For the whole text of 131,072 words, the sums are $$6.3 \times 10^{14}$$ against $$9.0 \times 10^{13}$$, which is 7 times less. There is one more case. While a dense model reads a prompt, it can rebuild its keys once, and then a pair costs 128 × 192 multiplications. Against that the gain is only 2.3.

{{SK:m_pays|In short: full attention is the steep line. The scout starts higher, because it adds work, and then rises 9 times more slowly.}}

These are counts, not times, for a program that truly skips the words that were not chosen. On a real GPU, reading scattered words from memory has its own price.

## Softmax in blocks

A prompt of 4,096 words in 32 heads has 32 × 4,096² scores. In 16-bit numbers, that grid is 1 GiB for a single layer. FlashAttention computes the exact answer and never stores it. The trick is a softmax that can be stopped and continued.

Cut the keys of one query into blocks. After some blocks, keep three things: the largest score so far $$m$$, the total $$\ell$$ and the mix $$o$$, both measured from $$m$$:

$$
\begin{gathered}
m = \max_j s_j, \\[6pt]
\ell = \sum_j e^{s_j - m}, \\[6pt]
o = \sum_j e^{s_j - m}\, v_j
\end{gathered}
$$

Subtracting $$m$$ keeps every power at 1 or below. A new block brings its own $$m'$$, $$\ell'$$ and $$o'$$. To join them, measure both from the same maximum:

<!--EQ: Softmax in blocks | Joins two blocks of scores, so the whole grid is never stored.-->
$$
\begin{aligned}
\hat{m} &= \max(m, m') \\
\hat{\ell} &= e^{m - \hat{m}}\,\ell + e^{m' - \hat{m}}\,\ell' \\
\hat{o} &= e^{m - \hat{m}}\,o + e^{m' - \hat{m}}\,o'
\end{aligned}
$$

Why is that exact? Each old term is $$e^{s_j - m}$$. Times $$e^{m - \hat{m}}$$ it is $$e^{s_j - \hat{m}}$$, which is what a single pass would have used. After the last block the answer is $$o/\ell$$, and the factor $$e^{-\hat{m}}$$ cancels. (A block that the mask hides completely is skipped.)

By hand, with the scores (2, 0, 1, 0) of "it" in two blocks. The values are (10, 0), (0, 0), (0, 10) and (0, 0):

| | $$m$$ | $$\ell$$ | $$o$$ |
|---|---|---|---|
| Block 1: cat, sat | 2 | 1 + 0.135 = 1.135 | (10, 0) |
| Block 2: mat, it | 1 | 1 + 0.368 = 1.368 | (0, 10) |
| Joined | 2 | 1.1353 + 0.3679 × 1.3679 = 1.639 | (10, 3.68) |

The answer is (10, 3.68) ÷ 1.639 = (6.1, 2.2), the same as with all four words at once. For each query the program keeps $$d_v + 2$$ numbers, for a text of any length.

{{SK:m_blocks|In short: keep the maximum, the total and the mix. A new block is scaled to the same maximum and added.}}

> [!PAPER] Dao et al. (2022), FlashAttention · Section 3.1 · page 5
> [![The FlashAttention equations that join the softmax of two blocks, with the sentence that softmax can be computed one block at a time](/img/attention/papers/p6-flash-blocks.png)](/img/attention/papers/p6-flash-blocks.png)
>
> **What it says:** With "some extra statistics", the maximum $$m(x)$$ and the sum $$\ell(x)$$, "we can compute softmax one block at a time".
>
> **What it means:**
>
> The number of multiplications does not fall. What falls is the traffic between the large, slow memory of a GPU and the small, fast one on its chip. The block is chosen so that it fits into the fast one.

[What attention costs](attention-the-cost-and-flashattention.md) measures this on a real machine.

## Summary

- A whole text makes $$n(n+1)/2$$ pairs. A window makes about $$nw$$.
- A classic layer that fills the whole grid costs $$2n^2D + 4nD^2$$ multiplications for a text. One new word costs $$2nD + 4D^2$$.
- A scout at one ninth of the price pays above $$n = \frac{9}{8}k$$ for one word, and from $$1.5k$$ for a whole text.
- The gain of a scout is limited by the ratio of the two prices, here 9.
- Softmax can be computed block by block with a maximum, a total and a mix. The result is exact.

**Next:** every design so far keeps a list of words. [The last maths page](attention-maths-linear-memory.md) puts them all into one small matrix.

## References

1. DeepSeek-AI. [*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*](https://arxiv.org/abs/2512.02556). 2025.
2. T. Dao et al. [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*](https://arxiv.org/abs/2205.14135). NeurIPS 2022.
3. A. Q. Jiang et al. [*Mistral 7B*](https://arxiv.org/abs/2310.06825). 2023.
4. Gemma Team. [*Gemma 3 Technical Report*](https://arxiv.org/abs/2503.19786). 2025.

<!--PAGE
slug: attention-maths-linear-memory
title: "The Maths of Attention, 6: Linear Memory"
description: "How a whole text fits into one small matrix, why it mixes up facts, and why correcting it is one step of learning."
-->

Write the fact "A is 10" into a small matrix, and then "B is 5". Ask for A, and the matrix says **13**. The two facts share one place, and a part of B leaks into A.

Yet 36 of the 48 layers in Qwen3-Next remember the past in such a matrix. This page shows how a text fits into it, how large the leak is, and how three small changes control it. Each change is proved, and at the end one map joins all equations of this section. The symbols are those of [the first maths page](attention-maths-scores-and-softmax.md).

> [!TIP] The whole idea in one minute
> Replace the power $$e^{q \cdot k}$$ by a product of two parts, one from the query and one from the key. Then the brackets can move, and all keys and values add up into one matrix $$S$$.
>
> Keys that are not at right angles disturb each other. The **delta rule** writes only the error, and that is one step of gradient descent. A **forget gate** fades old facts like a radioactive sample. Gated DeltaNet does both.

## Scores that split in two

Softmax uses the score function $$e^{q \cdot k}$$. Any function $$\operatorname{sim}(q, k)$$ that measures a match could take its place, if it is never below 0 and the total stays above 0. Some of these functions are a dot product of new vectors. They are called **kernels**:

<!--EQ: Kernel | A score that splits into one part from the query and one from the key.-->
$$
\operatorname{sim}(q, k) = \phi(q) \cdot \phi(k)
$$

$$\phi$$ is the **feature map**. For example, $$(q \cdot k)^2$$ with two numbers each is $$q_1^2k_1^2 + q_2^2k_2^2 + 2q_1q_2k_1k_2$$. So $$\phi(q) = (q_1^2,\, q_2^2,\, \sqrt{2}\,q_1q_2)$$ does it. For $$q = (1, 2)$$ and $$k = (3, 1)$$, both ways give 25.

Can $$e^{q \cdot k}$$ be split as well? Yes, but only with endlessly many features. Take random vectors $$g$$ of independent normal numbers with mean 0 and variance 1. For those, the mean of $$e^{g \cdot u}$$ is $$e^{\lVert u \rVert^2/2}$$. Put $$u = q + k$$, and multiply out the square:

$$
e^{q \cdot k} = \mathbb{E}_g\Big[\, e^{\,g \cdot q - \lVert q \rVert^2/2}\; e^{\,g \cdot k - \lVert k \rVert^2/2} \,\Big]
$$

Each factor belongs to one side only. The Performer (2020) averages over a limited number of such $$g$$ and comes close to softmax attention. (For the usual $$e^{q \cdot k/\sqrt{d}}$$, divide $$q$$ and $$k$$ by $$d^{1/4}$$ first.) Linear attention takes a simpler map and a new score, and trains the model with it:

$$
\phi(x) = \operatorname{elu}(x) + 1 = \begin{cases} x + 1 & x > 0 \\ e^x & x \le 0 \end{cases}
$$

So 2 becomes 3, and −2 becomes 0.14. The result is always positive, as shares must be.

## Move the brackets

Matrix products can be grouped in any way. Entry by entry, both sides add the same terms $$Q_{ic}K_{jc}V_{jr}$$:

<!--EQ: Moving the brackets | Without softmax the large grid is never needed.-->
$$
(QK^\top)\,V = Q\,(K^\top V)
$$

On the left stands an $$n \times n$$ grid, and on the right a matrix of $$d \times d_v$$. Count multiplications: $$n^2(d + d_v)$$ against $$2n\,d\,d_v$$. For 1,000 words and 16 numbers each, that is 32 million against 0.5 million. Softmax between $$QK^\top$$ and $$V$$ would block the move. It raises e to every entry of the grid, so the grid must come first.

Now do it for one word $$t$$ that sees only the past. Divide by the total, so that the shares add up to 1:

$$
o_t = \frac{\sum_{j \le t} \big(\phi(q_t) \cdot \phi(k_j)\big)\, v_j}{\sum_{j \le t} \phi(q_t) \cdot \phi(k_j)}
$$

A number times a vector can be written as $$(\phi(k_j)^\top \phi(q_t))\, v_j = v_j \phi(k_j)^\top \phi(q_t)$$. The query is the same in every term, so it leaves the sum:

<!--EQ: Linear attention | Reads the whole past from one matrix and one vector.-->
$$
o_t = \frac{S_t\, \phi(q_t)}{\zeta_t \cdot \phi(q_t)}, \qquad
\begin{aligned} S_t &= S_{t-1} + v_t\, \phi(k_t)^\top \\ \zeta_t &= \zeta_{t-1} + \phi(k_t) \end{aligned}
$$

$$S_t$$ has one row for each number of the value and one column for each number of $$\phi(k)$$. Both $$S$$ and $$\zeta$$ start at 0, get one more term with each word, and never grow. A network that carries a state of fixed size from step to step is an RNN.

By hand, with $$\phi$$ already applied: keys (2, 1) and (1, 2), values 3 and 6, query (1, 1). The memory is 3 × (2, 1) + 6 × (1, 2) = (12, 15), and $$\zeta$$ = (3, 3). The answer is 27 ÷ 6 = 4.5. With the list, the scores are 3 and 3, and (3 × 3 + 3 × 6) ÷ 6 = 4.5.

The answers differ from softmax, because the score is a new one. For a query of 1, keys 0 and 1, and values 3 and 6, softmax gives 5.19. Linear attention gives (2 × 3 + 4 × 6) ÷ 6 = 5.

{{SK:m_brackets|In short: the same three matrices, grouped in two ways. One way builds a grid of all pairs, and the other a small square.}}

## How much fits in

From here on, leave out $$\phi$$ and the division, as the newer designs do. Read the memory with a stored key $$k_i$$:

<!--EQ: Crosstalk | What a memory returns: the fact you want, and a part of every other fact.-->
$$
\begin{gathered}
S k_i = \sum_j v_j\,(k_j \cdot k_i) \\[6pt]
= \underbrace{v_i \lVert k_i \rVert^2}_{\text{the fact}} + \underbrace{\sum_{j \ne i} v_j\,(k_j \cdot k_i)}_{\text{crosstalk } \varepsilon}
\end{gathered}
$$

With A = 10 at the key (1, 0) and B = 5 at (0.6, 0.8), asking for A gives 10 + 5 × 0.6 = 13. Only keys at right angles are safe for any values, and $$d$$ numbers have room for only $$d$$ such directions.

How large is the leak for random keys of length 1? By symmetry, every coordinate of a random direction has the same average square. The $$d$$ squares add up to 1, so each is $$1/d$$ on average. Turn the axes so that $$k_i$$ is the first axis. Then $$k_j \cdot k_i$$ is one coordinate of $$k_j$$, so its average square is $$1/d$$.

The keys are independent of each other and of the values, so the mixed terms cancel on average, as in [the proof of √d](attention-maths-scaling-and-gradients.md#how-far-a-random-sum-spreads). Their squares add up. With values of equal length:

<!--EQ: Capacity of a memory | How the error grows with the number of stored facts.-->
$$
\begin{gathered}
\frac{\mathbb{E}\lVert \varepsilon \rVert^2}{\lVert v_i \rVert^2} = \frac{n-1}{d}, \\[6pt]
\text{typical relative error} = \sqrt{\frac{n-1}{d}}
\end{gathered}
$$

("Typical" means the root of the average square.) For $$d$$ = 64, 16 facts give 0.48 and 64 facts give 0.99. Measured, with random facts in a memory of 64 × 64: 0.49 and 1.00.

> [!PAPER] Schlag, Irie, Schmidhuber (2021), Linear Transformers Are Secretly Fast Weight Programmers · Section 4.1 · page 3
> [![The passage of Schlag et al. that says the keys need to be orthogonal and that storing more associations than dimensions gives a retrieval error](/img/attention/papers/p6-fwp-capacity.png)](/img/attention/papers/p6-fwp-capacity.png)
>
> **What it says:** To keep facts apart, "the respective keys need to be orthogonal". A space of $$d_{\text{dot}}$$ numbers has no more than $$d_{\text{dot}}$$ orthogonal vectors, so storing more "will result in a retrieval error".
>
> **What it means:**
>
> *Orthogonal* means at a right angle. The paper gives the hard limit for perfect keys, and the root above gives the typical error long before that limit, for random keys. The same paper brought the delta rule to transformers.

## The delta rule is one step of learning

Adding has a second fault: it cannot replace. Write x = 1 and later x = 5, and the memory says 6. So ask the memory first, and measure its error for the new pair:

$$
\begin{gathered}
\mathcal{L}_t(S) = \tfrac{1}{2}\, \lVert v_t - S k_t \rVert^2 \\[6pt]
= \tfrac{1}{2} \sum_r \Big(v_r - \sum_c S_{rc}\, k_c\Big)^2
\end{gathered}
$$

The entry $$S_{rc}$$ appears only in line $$r$$, with the factor $$-k_c$$. So the slope is $$-(v_r - \sum_{c'} S_{rc'} k_{c'})\,k_c$$, and for the whole matrix $$-(v_t - S k_t)\,k_t^\top$$. Take one step of size $$\beta_t$$ against it:

<!--EQ: Delta rule | Writes only the gap between the new value and what the memory says.-->
$$
S_t = S_{t-1} + \beta_t\,(v_t - S_{t-1} k_t)\, k_t^\top
$$

That is the **delta rule**. The memory learns while it reads, one step for each word. If it says 1 and the new value is 5, a step of 1 gives 5 and a step of 0.5 gives 3.

What is left of the error after the step? Multiply by $$k_t$$:

$$
v_t - S_t k_t = \big(1 - \beta_t \lVert k_t \rVert^2\big)\,(v_t - S_{t-1} k_t)
$$

With a key of length 1 and $$\beta_t = 1$$, nothing is left: **the newest fact is always recalled exactly.** With a key of length 2, the correction would be 4 times too large. That is why the keys are scaled to length 1.

### The same step as a projection

Sort the terms by what touches the old memory:

<!--EQ: Delta rule as a projection | Clears one direction of the memory, then writes the new value there.-->
$$
S_t = S_{t-1}\big(I - \beta_t\, k_t k_t^\top\big) + \beta_t\, v_t k_t^\top
$$

What does $$I - \beta k k^\top$$ do to a vector? Along $$k$$ it gives $$k - \beta k (k \cdot k) = (1 - \beta)\,k$$. To a vector $$u$$ at a right angle it gives $$u - \beta k (k \cdot u) = u$$. Every vector is a sum of two such parts. So the part along $$k$$ shrinks, and the part at a right angle stays. With $$\beta = 1$$ it flattens the space onto the plane at a right angle to $$k$$. That is a **projection**: doing it twice changes nothing more.

For $$k$$ = (0.6, 0.8) and $$\beta = 1$$ the matrix has the rows (0.64, −0.48) and (−0.48, 0.36). Apply it to the memory (10, 0) to get (6.4, −4.8), and write 5 × (0.6, 0.8) = (3, 4). The sum is (9.4, −0.8). It answers 5 for B, as it should, and 9.4 for A instead of 13.

{{SCENE:attn_project|A cloud of directions, and one key. The matrix in the brackets pulls every point towards the plane at a right angle to the key. At ½ it goes half of the way, at 1 the ball is flat, and at 2 every point comes out on the other side.}}

When are *all* facts recalled exactly? If the keys stand at right angles, a later write does not touch an earlier direction. So with full writes ($$\beta = 1$$) every fact stays exact, up to $$d$$ of them. If the keys overlap but none is a mix of the others, one pass usually leaves errors. Many rounds over the same facts make them as small as you like. In my check, 4 facts in 6 numbers had no error above $$10^{-15}$$ after 400 rounds. A model reads its text only once, so it must live with the rest.

{{SCENE:attn_lab_memory|It starts with A = 10 and B = 5 from the text, simply added. Switch to the delta rule: B becomes exact, and A is 9.4. Then write A and B again, five times each in turn, and both are right to two decimals. Leave the forget gate α at 1 for now. The next section explains it.}}

### A third way to say it

Both rules are also the answer to a small search: change the memory as little as possible, and fit a target $$u$$.

$$
S_t = \arg\min_S\; \lVert S - S_{t-1} \rVert^2 - 2\,(S k_t) \cdot u
$$

The slope is $$2(S - S_{t-1}) - 2\,u k_t^\top$$, and it is 0 at $$S = S_{t-1} + u k_t^\top$$. With $$u = v_t$$ this is plain adding. With $$u = \beta_t (v_t - S_{t-1}k_t)$$ it is the delta rule. The designs differ only in what they ask the memory to fit.

## The forget gate fades like a half-life

Multiply the whole memory by a number $$\alpha$$ between 0 and 1 before each write. Put the rule into itself again and again:

<!--EQ: Forget gate | Old facts fade by the same factor at every step.-->
$$
S_t = \alpha S_{t-1} + v_t k_t^\top = \sum_{j \le t} \alpha^{\,t-j}\, v_j k_j^\top
$$

A fact that is $$m$$ steps old has the weight $$\alpha^m$$. Half is left when $$\alpha^m = \tfrac{1}{2}$$, so the half-life is $$m = \ln 2 / (-\ln \alpha)$$. In a very long text, all weights together form a geometric series. Call its sum $$y = 1 + \alpha + \alpha^2 + \dots$$. Then $$\alpha y = y - 1$$, so $$y = 1/(1 - \alpha)$$.

| $$\alpha$$ | Half-life | Sum of all weights |
|---|---|---|
| 0.9 | 6.6 words | 10 |
| 0.99 | 69 words | 100 |
| 0.999 | 693 words | 1,000 |

After 10 words, 0.9 has kept 0.35 of a fact. After 500 words, 0.999 has kept 0.61.

Forgetting also limits the crosstalk. The leak of a fact that is $$m$$ steps old now counts $$\alpha^{2m}$$ in the sum of squares. For the newest fact, the sum $$\alpha^2 + \alpha^4 + \dots$$ takes the place of $$n - 1$$:

$$
\begin{gathered}
\text{relative error of the newest fact} \\[6pt]
\approx \sqrt{\frac{\alpha^2}{(1 - \alpha^2)\,d}}
\end{gathered}
$$

With $$\alpha$$ = 0.99 and $$d$$ = 64 the error rises to 0.88 and stays there, however long the text is. (Measured with 300 memories of 1,000 random facts each: 0.88.) The price is that old facts are gone.

{{SK:m_halflife|In short: every step keeps the same part of what is there. After one half-life half is left, after two a quarter.}}

## Both together: Gated DeltaNet, and one gate for each channel

**Gated DeltaNet** first forgets and then corrects. Call the faded memory $$\tilde{S} = \alpha_t S_{t-1}$$, and use the delta rule on it. Sorted by terms:

<!--EQ: Gated DeltaNet | Forgets a little, then corrects what the memory says for one key.-->
$$
\begin{gathered}
S_t = \alpha_t\, S_{t-1}\big(I - \beta_t\, k_t k_t^\top\big) \\[6pt]
+ \beta_t\, v_t k_t^\top, \\[6pt]
o_t = S_t\, q_t
\end{gathered}
$$

The memory holds 4, the new value is 10, and both gates are 0.5. Forget: 2. The gap is 8, and half of it is written: 6. With the formula: 0.5 × 4 × 0.5 + 0.5 × 10 = 6.

**Kimi Delta Attention** gives each number of the key its own gate. $$\alpha_t$$ is now a list, and $$\operatorname{Diag}(\alpha_t)$$ has it on the diagonal:

<!--EQ: Kimi Delta Attention | Gives every channel of the key its own speed of forgetting.-->
$$
\begin{gathered}
\tilde{S}_t = S_{t-1} \operatorname{Diag}(\alpha_t), \\[6pt]
S_t = \tilde{S}_t + \beta_t\,(v_t - \tilde{S}_t k_t)\,k_t^\top
\end{gathered}
$$

A diagonal matrix on the right scales columns: $$(\tilde{S}_t)_{rc} = (S_{t-1})_{rc}\,\alpha_{t,c}$$. Two columns hold 10 and 10, and the gates are 0.9 and 0.1. They become 9 and 1. Then correct with the key (1, 0), the value 5 and $$\beta$$ = 0.5: the first column goes to 9 − 2 = 7, and the second stays 1.

## The gate from a continuous equation

State-space models reach the same place from physics. Let one number $$s$$ leak away at the rate $$\nu$$ while an input $$u$$ flows in:

$$
\frac{ds}{dt} = -\nu\, s(t) + u
$$

Hold $$u$$ fixed for a step of length $$\Delta$$. To solve it, look at $$s - u/\nu$$. Its slope is $$-\nu(s - u/\nu)$$, so it only decays, by the factor $$e^{-\nu\Delta}$$. Bring $$u/\nu$$ back to the other side:

<!--EQ: State-space step | Turns a continuous leak into one step with a forget gate.-->
$$
s_{\text{new}} = \alpha\, s_{\text{old}} + \frac{1 - \alpha}{\nu}\, u, \qquad \alpha = e^{-\nu \Delta}
$$

With $$\nu$$ = 0.5, $$\Delta$$ = 0.8, $$s$$ = 2 and $$u$$ = 3: $$\alpha = e^{-0.4}$$ = 0.670, and the result is 1.3406 + 0.6594 × 3 = 3.319. For many numbers at once, $$ds/dt = \mathbf{A}s + \mathbf{B}u$$ becomes $$s_{\text{new}} = e^{\Delta \mathbf{A}} s_{\text{old}} + \mathbf{A}^{-1}(e^{\Delta \mathbf{A}} - I)\,\mathbf{B}u$$, by the same steps, if $$\mathbf{A}$$ has an inverse.

**So a forget gate is a leak, seen after one step.** The step $$\Delta$$ may depend on the word. An important word can then count as a long time, in which much is forgotten. The code of Qwen3-Next computes its gates like this:

$$
\begin{gathered}
\alpha_t = \exp\!\big(-\nu \operatorname{softplus}(e_t)\big), \\[6pt]
\beta_t = \operatorname{sigmoid}(b_t)
\end{gathered}
$$

$$e_t$$ and $$b_t$$ come from the word through learned layers, $$\nu = e^A$$ is a learned positive number for each head, and $$\operatorname{softplus}(x) = \ln(1 + e^x)$$ is always positive. Compare it with $$e^{-\nu\Delta}$$: the softplus is the length of the step. With $$\nu = 1$$, $$e_t = -4$$ gives a gate of 0.98, and $$e_t = 3$$ gives 0.05.

> [!PAPER] Gu, Dao (2023), Mamba · Section 3.5.1 · page 8, Theorem 1
> [![Theorem 1 of the Mamba paper: with one state, A equal to minus 1 and a softplus step, the selective state-space model becomes a classical gate](/img/attention/papers/p6-mamba-gate.png)](/img/attention/papers/p6-mamba-gate.png)
>
> **What it says:** With one state, a leak of 1, an input factor of 1 and a softplus step, the model becomes $$h_t = (1 - g_t)h_{t-1} + g_t x_t$$. Here $$g_t$$ is the sigmoid $$\sigma$$ of a linear layer.
>
> **What it means:**
>
> Put $$\nu = 1$$ into our gate: $$e^{-\ln(1 + e^x)} = 1/(1 + e^x)$$, which is 1 minus a sigmoid. So the old gate of an RNN and the leak of a continuous equation are one formula.

## One equation, and everything that follows from it

Every design of this section gives each word a weighted sum of earlier values:

<!--EQ: The general form | Every attention design is a choice of weights and of what is stored.-->
$$
o_t = \sum_{j \le t} w_{tj}\; v_j
$$

The designs differ in the weight $$w_{tj}$$ that word $$t$$ gives to word $$j$$:

| Change this | And you get |
|---|---|
| $$w_{tj} = e^{q_t \cdot k_j/\sqrt{d}}$$ ÷ total | softmax attention |
| turn $$q$$ and $$k$$ by their places | RoPE |
| times $$e^{-\mu(t-j)}$$, before dividing | ALiBi |
| weight 0 for $$t - j \ge w$$ | sliding window |
| weight 0 outside the best $$k$$ | sparse attention |
| one $$k_j, v_j$$ for several heads | MQA, GQA |
| $$k_j, v_j$$ opened from a note $$c_j$$ | MLA |
| $$w_{tj} = \phi(q_t) \cdot \phi(k_j)$$ ÷ total | linear attention, one matrix $$S$$ |
| $$w_{tj} = \alpha_{j+1} \cdots \alpha_t\,(q_t \cdot k_j)$$ | forget gates, Mamba-2 |
| $$v_j$$ replaced by the gap $$\beta_j(v_j - S_{j-1}k_j)$$ | delta rule |
| the gap after forgetting, $$\beta_j(v_j - \tilde{S}_j k_j)$$, and the gates | Gated DeltaNet, KDA |

The line between the two halves is softmax. Its score $$e^{q \cdot k}$$ does not split into a few features, so the model keeps a list. Replace $$e^{q \cdot k}$$ by a score that splits into a few features, and the past fits into one matrix.

{{SK:m_family|In short: one weighted sum. Going left keeps the list and saves on it. Going right removes softmax and keeps one matrix.}}

## Summary

- A score $$\phi(q) \cdot \phi(k)$$ lets the brackets move. The past becomes one matrix of fixed size (and a vector $$\zeta$$, if you divide).
- Random keys leak with a relative error of $$\sqrt{(n-1)/d}$$.
- The delta rule is one step of gradient descent on $$\frac{1}{2}\lVert v - Sk \rVert^2$$. With keys of length 1 and a full write, it recalls the newest fact exactly, and all facts if the keys stand at right angles.
- $$I - \beta k k^\top$$ shrinks the part along $$k$$ and leaves the rest.
- A gate $$\alpha$$ has the half-life $$\ln 2/(-\ln\alpha)$$, and it is a continuous leak seen after one step.

<details>
<summary>Run the checks yourself</summary>

[`code/attention/part6_check.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part6_check.py) tests the equations and the worked numbers of the six maths pages. It needs numpy and torch, and it reads the saved results in `code/attention/results`.

```bash
python part6_check.py     # one line for each check, and a total at the end
```

</details>

**Next:** [every equation of this section on one page](attention-every-equation.md), to look things up.

## References

1. A. Katharopoulos et al. [*Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*](https://arxiv.org/abs/2006.16236). ICML 2020.
2. K. Choromanski et al. [*Rethinking Attention with Performers*](https://arxiv.org/abs/2009.14794). ICLR 2021.
3. I. Schlag, K. Irie, J. Schmidhuber. [*Linear Transformers Are Secretly Fast Weight Programmers*](https://arxiv.org/abs/2102.11174). ICML 2021.
4. S. Yang, J. Kautz, A. Hatamizadeh. [*Gated Delta Networks: Improving Mamba2 with Delta Rule*](https://arxiv.org/abs/2412.06464). ICLR 2025.
5. Kimi Team. [*Kimi Linear: An Expressive, Efficient Attention Architecture*](https://arxiv.org/abs/2510.26692). 2025.
6. A. Gu, T. Dao. [*Mamba: Linear-Time Sequence Modeling with Selective State Spaces*](https://arxiv.org/abs/2312.00752). 2023.
7. T. Dao, A. Gu. [*Transformers are SSMs*](https://arxiv.org/abs/2405.21060). ICML 2024.
8. Qwen3-Next code: Hugging Face `transformers`, `models/qwen3_next/modeling_qwen3_next.py`.
