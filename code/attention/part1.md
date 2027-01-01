---
title: "Self-Attention: One Word Asks, the Others Answer"
description: "How does a model know what \"it\" refers to? One attention step worked by hand: score, shrink, share and mix."
date: 2026-10-04
tags: [attention, transformers, llm]
series: "Attention, From the Ground Up"
series_part: 1
motif: graph
accent: "#7c9cff"
---

<figure class="wide-scroll"><a class="pp-zoom" href="/img/attention/part1-self-attention-flow.png" title="Click to enlarge"><img src="/img/attention/part1-self-attention-flow.png" width="2576" height="762" alt="Self-attention as a flow chart. Token vectors make a query, a key and a value. Query and key go to match, mask and softmax, which gives the weights. The weights and the value go to a weighted mix of values. The result, softmax of Q K transposed over the square root of d k plus M, times V, is the context vector. M is the causal mask." /></a><figcaption>The path of this page, from left to right. Query and key decide how much each word counts, and the values are mixed in those shares. You will work out each step by hand here, except the mask, which comes on the next page.</figcaption></figure>

> The cat sat on the mat because it was tired.

Stop at "it". You have not read "was tired" yet. Which word would you look back at?

A language model looks back too. It gives every word it has read a **share of its attention**, and the shares add up to 1. Then it uses the shares to collect information from those words. Because the words of one text look at each other, this is called **self-attention**. Each separate calculation of this kind is an **attention head**, and a model has many of them.

I gave this sentence to a small model, Qwen2.5-0.5B, and looked inside all of its 336 heads. In one of them, "it" gives **83% of its attention to "cat"**. Nobody programmed this habit. The model learned it from text.

Where does a number like 83% come from? On this page we work one out by hand, with small numbers.

{{SK:a1_map|The path of the first six pages. This one is the first stop: one word asks, and every other word answers. The other five use the same four steps.}}

> [!TIP] The whole idea in one minute
> Every word becomes a list of numbers. To update a word, the model lets it **ask a question**. The question is compared with a **label** on every word it may see, and the matches become shares that add up to 1. Then the word takes in what the others **contain**, by share. All words do this at the same time. Many small copies, called heads, run side by side, and each can learn to look for something else.

This is page {{N:attention-1-self-attention}} of the series, and it needs nothing before it. Next come [all words at once](attention-all-words-at-once.md), [many heads](attention-many-heads.md), [what real heads learn](attention-what-real-heads-learn.md), [the cost](attention-the-cost-and-flashattention.md) and [the history](attention-where-it-came-from.md).

After those six pages the series makes attention cheaper in three ways. [Sharing](attention-2-mqa-gqa-mla.md) makes each word store less. [Windows and sparse attention](attention-3-sliding-window-sparse.md) make each word look at fewer words. [Linear attention](attention-4-linear-hybrid.md) keeps a memory of fixed size, and hybrid models use it in most of their layers.

## First: words become numbers

A model cuts text into **tokens**: whole words, parts of words, and punctuation marks. Our sentence is 11 tokens, with the full stop. Here every word is one token, and the full stop is one more, so I use both names.

Then each token becomes a **vector**, a list of numbers. The model learns these numbers in training. Words that are used in similar ways end up with similar lists.

{{FIG:p1_vectors|Every token becomes a vector (the numbers here are only an illustration). In a real model the list has hundreds or thousands of numbers.}}

At the start, the list for "it" is the same in every sentence. It cannot say *which* thing "it" is. That is the job of attention: to move information from "cat" into "it".

## The problem attention solved

Older neural translation models read a whole sentence into one list of numbers, and then wrote the translation from that list alone. Five words or fifty, the list had the same size, so long sentences became blurry. Attention keeps a separate note for every word and looks at the notes when it needs them.

{{SK:a1_squeeze|In short: the old model wrote the translation from one small summary. With attention, the writer looks back at every word each time it writes one, and leans on the words that matter now.}}

[Where the idea came from](attention-where-it-came-from.md#where-the-idea-came-from) tells that story, with the equations of 2014. The version that most models use now came in 2017, and it is the one we build next.

## One word asks, the others answer

Think of a library. You arrive with a question. Every book has a title on its back and pages inside. You compare your question with all the titles, and then you read mostly from the books that match best.

Each word plays all three parts. From its vector, the model makes three new ones:

- a **query** (Q), the question: *what am I looking for?*
- a **key** (K), the title: *what am I?*
- a **value** (V), the pages: *what do I hand over if I am chosen?*

{{SK:a1_library|In short: the word "it" brings a query. Every word shows a key, and the query is compared with all of them. The values of the best matches are what "it" takes away.}}

Three learned grids of numbers do this. A grid of numbers is a *matrix*. To multiply a vector by a matrix, you mix its numbers in a fixed way, and you get a new vector:

<!--EQ: Query, key and value | Turns the vector of one word into a question, a label and a content.-->
$$
q = x\,W_q \qquad k = x\,W_k \qquad v = x\,W_v
$$

Here $$x$$ is the vector of one word. $$W_q$$, $$W_k$$ and $$W_v$$ are the three matrices, the same for every word. Training adjusts them, so the model learns which questions are useful to ask. (Real layers add details. Qwen2.5 normalises $$x$$ first and adds a learned constant to each result.)

A small example: take the vector [1, 2] and a matrix with the rows [2, 0] and [0, 1]. The result is 1 × [2, 0] + 2 × [0, 1] = [2, 2]. Each number of the vector says how much of its row to take.

{{SCENE:attn_qkv|One word of two numbers meets three grids. Its 1 takes the first row of a grid once, and its 2 takes the second row twice. The rows fall on top of each other, and out come a query, a key and a value. Then press "Next word": other numbers, the same three grids.}}

Now follow "it" by hand. To keep the sums short, I use only four of the words, and I made up the vectors. Real ones are longer and learned, and their numbers have no names. Here the four numbers of a key mean: noun, alive, action, place. The two numbers of a value mean: living, flat.

| Word | Key | Value |
|---|---|---|
| cat | [1, 1, 0, 0] | [10, 0] |
| sat | [0, 0, 1, 0] | [0, 0] |
| mat | [1, 0, 0, 1] | [0, 10] |
| it | [0, 0, 0, 0] | [0, 0] |

The query of "it" is [2, 2, 0, 0]. It says: *I am looking for a noun, and for something alive.*

### Score: multiply and add

How well does a query match a key? Multiply them number by number and add up the results. This is the **dot product**:

<!--EQ: Dot product | Scores how well a question matches a label.-->
$$
q \cdot k = q_1 k_1 + q_2 k_2 + \dots + q_d k_d
$$

Here $$q_1$$ is the first number of the query, $$k_1$$ the first number of the key, and $$d$$ is how many numbers each has. For "it" and "cat": 2 × 1 + 2 × 1 + 0 × 0 + 0 × 0 = **4**. For "mat" only the first number matches, so the score is **2**. For "sat" and for "it" itself it is **0**. (Below, $$k_j$$ with the index of a word is the whole key of that word.)

### Shrink: divide by √d

Count the numbers in one key and call that count $$d$$. Our keys have 4 numbers, so $$d = 4$$ and $$\sqrt{d} = 2$$. Divide every score by 2:

<!--EQ: Scaled score | Keeps the typical size of a score the same for short and long vectors.-->
$$
s_j = \frac{q \cdot k_j}{\sqrt{d}}
$$

| | cat | sat | mat | it |
|---|---|---|---|---|
| Score | 4 | 0 | 2 | 0 |
| After ÷ 2 | 2 | 0 | 1 | 0 |

"Cat" still wins, but its lead is smaller. Why make the lead smaller? With hundreds of numbers in a key, even a chance match can give a huge score. [Why divide by √d?](attention-many-heads.md#why-divide-by-d) measures this.

### Share: softmax

Scores can be any size, and they can be negative. To mix values we need shares: positive numbers that add up to 1. **Softmax** makes them:

<!--EQ: Softmax | Turns any scores into shares that are positive and add up to 1.-->
$$
a_j = \frac{e^{s_j}}{e^{s_1} + e^{s_2} + \dots + e^{s_n}}
$$

Here $$s_j$$ is the score of word $$j$$ after the division, and $$n$$ is the number of words. $$e$$ is about 2.718, and $$a_j$$ is the share that word $$j$$ gets. A power of $$e$$ is always positive, and dividing by the total makes the shares add up to 1.

By hand: $$e^2 = 7.39$$, $$e^0 = 1$$, $$e^1 = 2.72$$, $$e^0 = 1$$. The total is 12.11. So "cat" gets 7.39 ÷ 12.11 = **0.61**, "mat" gets **0.22**, and the other two get **0.08** each. (Rounding makes the sum 0.99.) These shares are the **attention weights**.

### Mix: add up the values

The answer to "it" is the sum of all values, each multiplied by its share:

<!--EQ: The answer of one word | Adds up the contents of all words, each by its share.-->
$$
z = \sum_{j=1}^{n} a_j\, v_j
$$

Here $$v_j$$ is the value of word $$j$$, and $$z$$ is the result. The sign $$\sum$$ says: do this for every word $$j$$ and add everything up. For us:

$$
\begin{aligned}
z &= 0.61 \times [10, 0] + 0.08 \times [0, 0] \\
&\quad + 0.22 \times [0, 10] + 0.08 \times [0, 0] \\
&= [6.1,\ 2.2]
\end{aligned}
$$

"It" had nothing of its own to give. Now it receives 6.1 of "living" and only 2.2 of "flat".

{{SCENE:attn_ask|Replay the calculation. Watch "cat": it scores 4, falls to 2 after the division, and gets a share of 0.61. In the last step its value brings in 6.1 of "living".}}

The answer does not replace the old vector. The layer **adds** it:

$$
x' = x + \text{answer}
$$

Here $$x$$ is the vector of the word before the attention step, and $$x'$$ is the vector after it. A separate small example: if $$x$$ is [1, 2] and the answer is [6.1, 2.2], then $$x'$$ is [7.1, 4.2]. So a word keeps what it was and gains what it found. (A real layer first joins the answers of several heads and brings them back to the size of $$x$$. [Many heads](attention-many-heads.md) shows how.)

Do not read a share as a prediction. The 0.61 says how much "it" takes from "cat". It does not say how likely any next word is. The new vector goes through more layers, and only at the very end does the model give a probability to every possible next word.

{{SK:a1_steps|In short: score, shrink, share, mix. Four small sums turn "which word do I need?" into one new vector.}}

Now look at the picture at the top of this page again. It shows the same step for all the words together.

Capital Q, K and V hold the queries, keys and values of all the words. The size $$d_k$$ is our $$d$$ from above. Only M is new. This **causal mask** hides the words that come later. In our example "it" is the last word, so nothing was hidden from it. The [next page](attention-all-words-at-once.md) explains the capital letters and the mask.

<details>
<summary>Why multiplying and adding measures a match</summary>

Draw the two vectors as arrows. Two things decide the result: how long the arrows are, and the angle between them.

$$
q \cdot k = \lVert q \rVert \, \lVert k \rVert \cos\theta
$$

Here $$\lVert q \rVert$$ is the length of the arrow $$q$$, and $$\theta$$ is the angle. For [1, 0] and [2, 2] the lengths are 1 and 2.83 and the angle is 45°, so the result is about 2.83 × 0.71 = 2.01. Without rounding it is exactly 2, the same as the sum 1 × 2 + 0 × 2.

{{FIG:p1_dot|For arrows of the same length, the dot product is large when they point the same way, zero at a right angle, and negative when they point in opposite directions.}}

</details>

## Summary

- A model turns every word into a vector. Attention moves information between those vectors.
- Each word makes a **query**, a **key** and a **value**: what it looks for, what it is, and what it hands over.
- Score with the dot product, shrink by √d, share with softmax, mix the values. In the worked example the scores 4, 0, 2, 0 become the shares 0.61, 0.08, 0.22, 0.08.
- The layer adds the answer to the word's own vector. A share says where a word looks. It is not the probability of a next word.

**Next:** [All words at once](attention-all-words-at-once.md) lets every word ask in the same step. It also shows why some words must stay hidden.

## References

1. A. Vaswani et al. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
2. Qwen Team. [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B), the model with the head that gives 83% to "cat".

<!--PAGE
slug: attention-all-words-at-once
title: "All Words at Once: Matrices, Masks and the Missing Order"
description: "The same step for a whole text in one calculation, who may look at whom, and why attention alone cannot see the order of words."
-->

<figure class="wide-scroll"><a class="pp-zoom" href="/img/attention/part1-all-words-flow.png" title="Click to enlarge"><img src="/img/attention/part1-all-words-flow.png" width="2576" height="1268" alt="Parallel attention with a causal mask as a flow chart. Position signals go into the token vectors, which make the rows of Q, K and V. Q and K go to the scores plus mask, Q K transposed over the square root of d plus M, with a staircase grid: each token sees itself and the past, and the future is hidden. A softmax on each row then mixes the values V. Out comes one context vector per token. After the rest of the model, these give the next-token guesses in parallel: one pass, many lessons." /></a><figcaption>The path of this page, from left to right. In the small grid, each row is one token, and it sees itself and the tokens before it. So one pass gives a guess at every place.</figcaption></figure>

Take 200 words, write down the answer that one attention layer gives to each of them, and then shuffle the words. I tried it with random vectors, no mask and no information about position. Every word got **the same answer as before**, with a difference of $$10^{-15}$$, which is rounding. The layer did not notice that the text was in another order.

A real model must know the order. And a model that learns to write must not look at words that come later. Both problems show in one equation, and this page builds it.

The page starts from [one word that asks](attention-1-self-attention.md): score, shrink, share, mix.

> [!TIP] The whole idea in one minute
> Stack the questions of all words into one table and do the same with the labels and the contents. Two matrix multiplications then give every answer together. A **mask** says who may look at whom: for a model that writes, each word sees only itself and the words before it. That rule also turns one text into many lessons, one for each next word. And without extra help, attention sees a bag of words, not a sentence.

## All words at once

Every word asks its own question, not only "it". So stack the queries of all words as the rows of one matrix $$Q$$, and do the same for the keys and the values. One matrix multiplication then gives every score. This is why attention is fast on a GPU.

One rule is missing. A language model learns by guessing the **next** word at every place:

| It may see | It must guess |
|---|---|
| The | cat |
| The cat | sat |
| The cat sat | on |

If "cat" could look at "sat", the model could copy the answer and learn nothing useful. And when it writes, later words do not exist yet. So we hide the future. This rule is the **causal mask**.

{{SK:a1_mask|In short: every word sees itself and the words before it. The six dashed cells are the future.}}

### Hiding a word with minus infinity

How do you hide a word? Add a number $$m_j$$ to its score before softmax. It is 0 for a word that may be seen and $$-\infty$$ for a word that must stay hidden:

<!--EQ: Softmax with a mask | Gives a hidden word a share of exactly zero, and the others still add up to 1.-->
$$
a_j = \frac{e^{s_j + m_j}}{\sum_{k=1}^{n} e^{s_k + m_k}}, \qquad m_j \in \{0, -\infty\}
$$

Here $$s_j$$ is the score of word $$j$$ after the division by $$\sqrt{d}$$, $$n$$ is the number of words, and $$k$$ visits every word. Since $$e^{-\infty} = 0$$, a hidden word adds nothing above the line and nothing below it.

Take the second word of four, and let all its scores be 0:

$$
\begin{aligned}
[0, 0, 0, 0] + [0, 0, -\infty, -\infty] &= [0, 0, -\infty, -\infty] \\
\operatorname{softmax} &= [0.5, 0.5, 0, 0]
\end{aligned}
$$

The two future words get exactly nothing. A score of 0 would not hide them. It would still count as $$e^0 = 1$$, and all four words would get 0.25.

Now with the scores of the worked example, 2, 0, 1, 0, and the last two words hidden. The sum is $$e^2 + e^0 = 8.39$$, so the shares are 0.88, 0.12, 0 and 0. Setting the last two scores to 0 instead gives 0.71, 0.10, 0.10 and 0.10. That is a leak of the future.

One case breaks. If a row hides *every* word, the sum is 0, and 0 ÷ 0 is not a number. The softmax of PyTorch then returns `nan`, and it spreads through the model. So each row must keep at least one visible word, or the program must treat that row separately. (PyTorch's own attention function returns zeros for such a row in recent versions.)

### The equation for the whole text

Here is everything on one line, the most important equation of this series:

<!--EQ: Scaled dot-product attention | One step of attention for all words of a text together, with a mask.-->
$$
\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d}} + M\right) V
$$

Read it from the inside out.

- $$QK^\top$$ is a grid with the dot product of every query with every key. The $$^\top$$ turns the rows of $$K$$ into columns, so that the multiplication lines up.
- $$\sqrt{d}$$ is the shrink step, where $$d$$ is the count of numbers in a key.
- $$M$$ is the mask: 0 where looking is allowed and $$-\infty$$ where it is not. Softmax turns $$-\infty$$ into a share of exactly 0.
- softmax works on each row by itself, so every word has its own shares.
- Multiplying by $$V$$ is the mix step, for all rows at once.

Follow the sizes with our four words. Every query meets every key, so there are 4 × 4 = 16 scores. Softmax turns them into 16 shares. Then each row of shares mixes the values, which have two numbers each.

| What we have | Rows | Numbers per row |
|---|---|---|
| Queries $$Q$$, and keys $$K$$ | 4 words | 4 |
| Attention weights | 4 words | 4, one for each word |
| Values $$V$$ | 4 words | 2 |
| Answers | 4 words | 2 |

**All rows by hand, with two words.** Let the queries and the keys be [1, 0] for the first word and [0, 1] for the second, and the values [10, 0] and [0, 10]. Here $$d = 2$$, so a match scores $$1/\sqrt{2} = 0.71$$:

$$
\begin{aligned}
\frac{QK^\top}{\sqrt{d}} + M &= \begin{bmatrix} 0.71 & -\infty \\ 0 & 0.71 \end{bmatrix} \\
\operatorname{softmax} &= \begin{bmatrix} 1 & 0 \\ 0.33 & 0.67 \end{bmatrix} \\
\text{times } V &= \begin{bmatrix} 10 & 0 \\ 3.3 & 6.7 \end{bmatrix}
\end{aligned}
$$

The first word sees only itself. The second takes one third from the first word and two thirds from itself.

{{SK:a1_shapes|In short: questions times labels give one score for every pair. Shares times contents give one answer for every word.}}

In general, with $$n$$ words, $$d$$ numbers per key and $$d_v$$ per value:

$$
\underbrace{(n \times d)(d \times n)}_{QK^\top \text{ gives } n \times n}
\;\rightarrow\;
\underbrace{(n \times n)(n \times d_v)}_{\text{gives } n \times d_v}
$$

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · Section 3.2.1 · page 4, Equation (1)
> [![Section 3.2.1 of Attention Is All You Need, with the definition of scaled dot-product attention and Equation 1 highlighted](/img/attention/papers/vaswani-scaled-dot.png)](/img/attention/papers/vaswani-scaled-dot.png)
>
> **What it says:** Take the dot products of a query with all keys, divide each by $$\sqrt{d_k}$$, apply softmax, and use the result to weight the values. For many queries at once, stack them into matrices: $$\operatorname{softmax}(QK^T/\sqrt{d_k})V$$.
>
> **What it means:**
>
> This is our worked example, for every word at once. The paper writes $$d_k$$ where this page writes $$d$$. It leaves the mask out of the equation and shows it as an optional step in its Figure 2.
>
> In the 2014 version a small network computed each score. Here one matrix multiplication computes all of them, and that is what GPUs do best.

In code, each step is one line:

```python
import math, torch

def self_attention(x, Wq, Wk, Wv, causal=True):
    """x holds one vector per token. Returns the attention weights A and the new vectors Z."""
    Q, K, V = x @ Wq, x @ Wk, x @ Wv                   # queries, keys and values
    scores = Q @ K.T / math.sqrt(K.shape[-1])          # score every pair, and shrink
    if causal:                                         # hide the future
        T = x.shape[0]
        future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))
    A = torch.softmax(scores, dim=-1)                  # share: each row adds up to 1
    return A, A @ V                                    # mix the values
```

I ran it on four tokens, `The cat sat down`, with random matrices. Nothing is learned here, so the shares mean nothing. The shape is what counts.

{{FIG:p1_toy|The attention weights that the code printed. Each row is one token and shows how much it looks at each token in the columns. Empty cells are the future.}}

- **`The` can look only at itself**, so its row is a single 1.00.
- **Every row adds up to 1.** A word can choose *where* to look, but it always spends all of its attention.
- **There is one cell for every pair of words.** 4 tokens make 16 cells. 1,000 tokens make 1,000,000, in every head of every layer. The rest of the series is about that number.

The grid describes the *calculation*. A program does not have to store it. [FlashAttention](attention-the-cost-and-flashattention.md#flashattention-the-same-answer-without-the-table) works through the grid in small blocks and never keeps the whole of it in memory.

## Who may look at whom

The causal mask is one choice of several. The equation stays the same, and only the pattern of 0 and $$-\infty$$ in $$M$$ changes. Count the allowed pairs for six words, out of 6 × 6 = 36:

| Mask | Who sees whom | Allowed pairs | Used for |
|---|---|---|---|
| none | every word sees every word | 36 | BERT, and most models that read images |
| causal | itself and the words before | 21 | models that write: GPT, Llama, Qwen |
| packed documents | itself and the words before, in the same document | 12, for two documents of 3 words | training on many short texts in one row |
| prefix | the first part sees itself in full, the rest is causal | 24, for a prefix of 3 | read a question freely, then write |
| padding | nobody looks at filler, and filler does not ask | 10, for 4 real words in a causal model | texts of unequal length in one batch |

{{SK:a1_masks|In short: four patterns of visible pairs for six words. Only the pattern changes, never the equation.}}

**No mask.** BERT reads a finished sentence and fills in missing words, so each word may look in both directions. Its `[MASK]` token is something else: it replaces a word in the text, and it does not hide a pair.

**Padding.** A batch needs rows of equal length, so short texts get filler at the end. Krell et al. (2021) prepared Wikipedia for BERT in rows of 512 tokens, and up to 50% of all tokens were filler. The mask hides it, but the computer still works on it.

**Packed documents.** So training programs put several texts in one row, without filler. Then a word of the second text must not look into the first. The report of Llama 3 says that this made little difference in standard pre-training. It was important for later training on very long rows.

I checked what the block between two texts does. Our sentence stood after another one about the stock market, in Qwen2.5-0.5B, with positions that start again at 0. The model ends with one score for every token it knows, a *logit*, and softmax turns the logits into probabilities. With the block, the logits of our sentence are the same as when it stands alone, up to a difference of 0.00015. With only the causal mask, one of them moved by 17.4.

**Prefix.** The model may read the first part in both directions, because it does not have to guess it. From there on it writes, so the rest is causal. PaliGemma uses this for a picture and a question, followed by the answer.

> [!PAPER] Raffel et al. (2019), Exploring the Limits of Transfer Learning (T5) · Figure 3 · page 16
> [![Figure 3 of the T5 paper: three attention mask patterns, fully visible, causal, and causal with prefix](/img/attention/papers/p1-t5-masks.png)](/img/attention/papers/p1-t5-masks.png)
>
> **What it says:** A dark cell means that output $$i$$ may look at input $$j$$. Left is a fully visible mask, in the middle a causal mask, and right a causal mask with a prefix.
>
> **What it means:**
>
> The rows are numbered from the bottom up here, so the staircase is turned over. The patterns are the ones in our table. The authors compared model types with the same equation inside, and the mask is one of the main things that separates them.

## One pass, many lessons

The causal mask hides information. It also makes training fast, and that is easy to miss.

Row $$t$$ of the table sees only the words 1 to $$t$$. So its answer is the same as if the text had stopped there. One pass over the whole text holds the result of every shorter text, and each place can make its own guess of the next word. The loss is the average over all guesses:

<!--EQ: Next-word loss | Trains a model on every place of a text in one pass.-->
$$
\mathcal{L} = -\frac{1}{n-1} \sum_{t=1}^{n-1} \log p(w_{t+1} \mid w_1, \dots, w_t)
$$

Here $$w_t$$ is the word at place $$t$$, and $$p(w_{t+1} \mid w_1, \dots, w_t)$$ is the probability that the model gives to the true next word after the first $$t$$ words. The natural logarithm turns a probability of 1 into a loss of 0, and a small probability into a large loss. By hand, with two guesses of 0.5 and 0.25: the losses are 0.69 and 1.39, and the average is 1.04.

Our sentence has 11 tokens, so one pass gives 10 lessons. These are the guesses of Qwen2.5-0.5B:

| It has read | True next token | Probability | Loss |
|---|---|---|---|
| The | cat | 0.000037 | 10.21 |
| The cat | sat | 0.007 | 5.01 |
| The cat sat | on | 0.78 | 0.24 |
| The cat sat on | the | 0.56 | 0.59 |
| The cat sat on the | mat | 0.84 | 0.17 |
| ... on the mat | because | 0.004 | 5.51 |
| ... mat because | it | 0.30 | 1.20 |
| ... because it | was | 0.41 | 0.89 |
| ... it was | tired | 0.017 | 4.09 |
| ... was tired | . | 0.32 | 1.15 |

The average loss is 2.91. I also ran the model 11 times: on the first word, on the first two, and so on. The logits agree with the single pass to 0.00015, on values of up to 20.

Some guesses do not count. In a row with two documents, the last word of the first cannot know how the second begins, so training programs leave that guess out of the average. They do the same with filler.

{{SK:a1_onepass|In short: the sentence goes in once, and every place makes its own guess. The mask makes sure that no place has seen the answer.}}

A model without a mask cannot do this, because every place has already seen the next word. BERT picks 15% of the tokens instead, hides most of them, and must guess those.

The same fact helps when a model writes. An earlier row never changes when a new word arrives, so its keys and values can be stored and used again. That store is the [KV cache](llm-inference-2-kv-cache.md).

## What attention cannot see: the order

Look at the equation again. Nothing in it says *where* a word stands. Take away the mask, give the model no positions, and shuffle the words. The answers come out shuffled in the same way, and not one number changes:

<!--EQ: Shuffled words, shuffled answers | Shows that attention without a mask and without positions cannot see the order of the words.-->
$$
\text{Attention}(PX) = P \;\text{Attention}(X)
$$

Here $$X$$ holds one word per row, and $$\text{Attention}(X)$$ is short for the whole step with $$Q = XW_q$$, $$K = XW_k$$ and $$V = XW_v$$. The matrix $$P$$ only reorders rows. (Mathematicians call this *permutation equivariance*.) Shuffled words give shuffled queries, $$(PX)W_q = P(XW_q) = PQ$$, and the same holds for $$K$$ and $$V$$. The rest takes three steps.

$$
\begin{aligned}
(PQ)(PK)^\top &= P\,(QK^\top)\,P^\top \\
\operatorname{softmax}(P\,S\,P^\top) &= P \operatorname{softmax}(S)\, P^\top \\
P\,A\,P^\top\, P V &= P\,(A V)
\end{aligned}
$$

First, the same scores appear, in other rows and columns. $$S$$ stands for the scores after the division. Second, softmax works inside a row, and a row with the same numbers in another order gives the same shares in that order. Third, $$P^\top P = I$$: it shuffles and puts everything back. $$A$$ is the table of shares.

**A tiny example.** Three words have the vectors cat = [1, 0], sat = [0, 1] and mat = [1, 1]. To keep it short, query, key and value are the vector itself. "Cat" scores 1, 0 and 1. Divided by $$\sqrt{2}$$ that is 0.71, 0 and 0.71, and softmax gives 0.40, 0.20 and 0.40. Its answer is 0.40 × [1, 0] + 0.20 × [0, 1] + 0.40 × [1, 1] = [0.80, 0.60].

Now write the words as mat, cat, sat. "Cat" meets the same three keys, in another order. The same three terms are added, and the answer is [0.80, 0.60] again.

{{SCENE:attn_shuffle|Three words change places. Without a mask each answer travels with its word and stays the same. With the causal mask the answers change, because each word now sees other words before it.}}

{{SK:a1_shuffle|In short: move the words, and the answers move with them. None of the six numbers changes.}}

With the causal mask the rule breaks, because a word at another place sees other words. In the test with 200 random words, the largest difference grew from $$10^{-15}$$ to 2.45. But inside the part that a word may see, the order is still invisible. Swap two earlier words, and the same terms are added in another order. Take "the cat sees the dog **and**" and "the dog sees the cat **and**". In the first layer, "and" gets exactly the same answer in both.

That is one layer. In a deep model the mask itself gives a hint, because each place has mixed a different set of earlier words, and the next layer reads those mixes. Take two layers that only average what they may see. The inputs 1, 0, 0 become 1, 1/2, 1/3, and the inputs 0, 1, 0 become 0, 1/2, 1/3. The last place cannot tell them apart. But the second layer averages those three numbers, and the last place gets 11/18 in one case and 5/18 in the other. Haviv et al. (2022) trained models without any position numbers, and those models still learned a lot about the order.

Most models do not rely on that hint. They put the position into the numbers. The first transformer added a position vector to each word:

$$
x_t = \text{word}_t + p_t
$$

Here $$\text{word}_t$$ is the vector of the word at place $$t$$, and $$p_t$$ is a vector that depends only on the place. With made-up numbers, [0.8, −1.2] with the position vector [0.1, 0.5] becomes [0.9, −0.7]. The same word at another place becomes another vector.

Most models today rotate the queries and the keys instead, by an angle that grows with the position. [Position before RoPE](attention-position-before-rope.md) tells how these methods grew, and [RoPE](attention-rope.md) builds the rotation. The position layer of the first transformer has [its own section in the paper series](/papers/transformer/part-2-the-architecture/).

The picture at the top of this page adds the position to the token vectors, as the first transformer did. A model with RoPE has no arrow there. It turns Q and K just before the scores.

## Summary

- For all words at once: $$\operatorname{softmax}(QK^\top/\sqrt{d} + M)\,V$$. Every row of shares adds up to 1.
- The mask $$M$$ adds $$-\infty$$ to the pairs that must stay hidden. The **causal mask** hides the future. Other masks hide filler, separate documents, or free a prefix.
- With the causal mask, one pass over $$n$$ words gives $$n - 1$$ lessons, because each place sees only its own past.
- Without a mask and without positions, shuffled words give shuffled answers. The equation has no word order in it, so most models put the position into the numbers.

**Next:** [Many heads](attention-many-heads.md) runs this whole calculation several times side by side, and explains the division by √d.

## References

1. A. Vaswani et al. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
2. T. Dao et al. [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*](https://arxiv.org/abs/2205.14135). NeurIPS 2022.
3. J. Devlin et al. [*BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*](https://arxiv.org/abs/1810.04805). NAACL 2019.
4. C. Raffel et al. [*Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*](https://arxiv.org/abs/1910.10683). 2019.
5. M. M. Krell et al. [*Efficient Sequence Packing without Cross-contamination*](https://arxiv.org/abs/2107.02027). 2021.
6. Llama Team. [*The Llama 3 Herd of Models*](https://arxiv.org/abs/2407.21783), Section 3.2. 2024.
7. L. Beyer et al. [*PaliGemma: A Versatile 3B VLM for Transfer*](https://arxiv.org/abs/2407.07726). 2024.
8. J. Lee et al. [*Set Transformer*](https://arxiv.org/abs/1810.00825), on blocks that treat the input as a set. ICML 2019.
9. A. Haviv et al. [*Transformer Language Models without Positional Encodings Still Learn Positional Information*](https://arxiv.org/abs/2203.16634). 2022.
10. The measurements: [`part1_masks.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part1_masks.py), on a CPU, with 64-bit numbers for the shuffle and 32-bit numbers for Qwen2.5-0.5B.

<!--PAGE
slug: attention-many-heads
title: "Many Heads, and Why the Scores Are Divided by √d"
description: "Why one question per word is not enough, how the answers are put together, and the small division that keeps training alive."
-->

<figure class="wide-scroll"><a class="pp-zoom" href="/img/attention/part1-many-heads-flow.png" title="Click to enlarge"><img src="/img/attention/part1-many-heads-flow.png" width="2576" height="1432" alt="Multi-head attention as a flow chart. The token vectors X go to head 1, head 2 and so on up to head h. Each head has its own Q, K and V projections and runs scaled attention. The results are concatenated, mixed by the matrix W o, and become the multi-head output. A second row shows the inside of each head: the scores Q K transposed, the division by the square root of d k, then softmax and the weights times V. A note says that scaling keeps the logits in a useful range and that QK norm further stabilises the scores." /></a><figcaption>The path of this page. The upper part shows many heads side by side, joined and mixed at the end. The lower part looks inside one head, where the division by √d keeps the scores in range.</figcaption></figure>

Cut the queries and keys of a model into eight pieces, and it can ask eight questions instead of one. The number of weights stays exactly the same: 1,048,576 in one such layer of the first transformer, with one head or with eight.

Then there is the small division by √d, which looks like a detail. Without it, one *random* word out of 64 took **95% of the attention** in my test, although nothing in the numbers meant anything.

This page builds on [the equation for a whole text](attention-all-words-at-once.md).

> [!TIP] The whole idea in one minute
> One softmax gives one weighted average, and a word often needs several things. So a layer runs several small attention calculations, called **heads**, each on a short piece of the numbers. Their answers are placed side by side, and one last matrix mixes them. Long vectors make scores that lie far apart, and then softmax picks a single winner. The division by √d keeps them closer together. Newer models also normalise every query and key first.

## Many heads instead of one

One set of three matrices asks one kind of question. A word often needs several answers: who am I, which word stood just before me, what is the verb. One softmax gives one weighted average, and an average of several needs is a blur.

So a model runs several attention calculations side by side. Each one is a **head**, with its own three matrices, and each can learn to look for something else.

{{FIG:p1_heads|Multi-head attention. Each head has its own matrices and its own pattern. The results are placed side by side and mixed by one more matrix, called Wo.}}

<!--EQ: One head | The same attention step with the head's own three matrices.-->
$$
\text{head}_i = \text{Attention}(X W_q^{(i)},\; X W_k^{(i)},\; X W_v^{(i)})
$$

<!--EQ: Multi-head attention | Puts the answers of all heads side by side and mixes them with one matrix.-->
$$
\text{MultiHead}(X) = \text{Concat}(\text{head}_1, ..., \text{head}_h) W_o
$$

$$X$$ holds the vectors of all words, one per row. $$W_q^{(i)}$$, $$W_k^{(i)}$$ and $$W_v^{(i)}$$ are the matrices of head $$i$$, and $$h$$ is the number of heads. **Concat** places the results side by side, so each word gets one long vector again. $$W_o$$ mixes the heads, so that what one head found can be used together with what another found.

By hand, with two heads that each return one number, 2 and 3: side by side they make [2, 3]. With the rows [1, 1] and [1, −1] in $$W_o$$, the result is 2 × [1, 1] + 3 × [1, −1] = [5, −1]. Both new numbers now hold something from both heads.

{{SK:a1_blur|In short: one head that needs two things brings back a blur. Two heads bring back each of them whole, and one matrix puts them together.}}

### What the output matrix does

Look at that sum again. The first head brings 2 and adds its own row of $$W_o$$, and the second brings 3 and adds its row. This holds in general. Cut $$W_o$$ into one block of rows for each head, and the join disappears:

<!--EQ: Multi-head attention as a sum | Shows that every head adds its own separate piece to the word.-->
$$
\text{MultiHead}(X) = \sum_{i=1}^{h} \text{head}_i \, W_o^{(i)}
$$

Here $$W_o^{(i)}$$ is the block of rows of $$W_o$$ that belongs to head $$i$$. So the heads never wait for each other. Each one writes its own piece into the word's vector, and the pieces are added up. That is why one head can be switched off alone to see what it did, as [the next page](attention-what-real-heads-learn.md) does. [Paths through the model](/papers/transformer-circuits/part-3-paths-through-the-model) builds a whole theory on this sum.

The matrix has a second job. Without $$W_o$$, head 1 could write only into the first numbers of the vector, head 2 only into the next ones, and so on. $$W_o$$ lets every head write anywhere.

$$W_o$$ also brings the result back to the width of $$X$$. So the "add the answer" step for a whole layer is:

$$
X' = X + \text{MultiHead}(X)
$$

A word with the vector [1, 2] and the answer [5, −1] leaves with [6, 1]. (Real layers also normalise the numbers before or after this step.)

### Many narrow heads cost the same as one wide head

Do eight heads cost eight times as much? No, because each head works with shorter vectors:

$$
d_{\text{head}} = \frac{d_{\text{model}}}{h} = \frac{512}{8} = 64
$$

$$d_{\text{model}}$$ is the length of a word's vector. The first transformer used exactly these numbers. Eight heads of 64 multiply about as many numbers as one head of 512.

Count the weights. Each head has three matrices that turn $$d_{\text{model}}$$ numbers into $$d_{\text{head}}$$ numbers, and $$W_o$$ is one matrix of $$h\,d_{\text{head}}$$ by $$d_{\text{model}}$$:

<!--EQ: Weights of an attention layer | Counts the learned numbers. The number of heads drops out when the heads split the width between them.-->
$$
\underbrace{3 \times h \times d_{\text{model}}\, d_{\text{head}}}_{W_q,\, W_k,\, W_v} + \underbrace{h\, d_{\text{head}} \times d_{\text{model}}}_{W_o} = 4\, d_{\text{model}}^2
$$

The $$h$$ drops out because $$h \, d_{\text{head}} = d_{\text{model}}$$. With 8 numbers per word and 2 heads of 4, that is 3 × 2 × 8 × 4 + 8 × 8 = 256. With 1 head of 8 it is 3 × 8 × 8 + 64 = 256 again. For $$d_{\text{model}}$$ = 512 it is 4 × 512² = 1,048,576.

The multiplications for the scores are equal too. For $$n$$ words, $$h$$ heads make $$h \times n^2$$ scores of $$d_{\text{head}}$$ multiplications each, and that is $$n^2 d_{\text{model}}$$. Only one thing grows with the number of heads: there are $$h$$ tables of shares, so softmax runs on $$h$$ times as many numbers.

{{SK:a1_width|In short: one wide head or eight narrow ones use the same weights. The narrow ones give eight patterns of attention instead of one.}}

{{SCENE:attn_split|One word of 8 numbers, in a text of four words, goes through 1, 2 or 4 heads. Watch the pieces come apart, get their own answers, stand side by side again and mix. For the whole text, the multiplications for the scores stay at 4 × 4 × 8 = 128.}}

The cut has a price: each word is squeezed into 64 numbers before a head compares it with others. And the rule $$d_{\text{head}} = d_{\text{model}} / h$$ is a habit, not a law. Qwen3-0.6B has vectors of 1,024 numbers and 16 heads, and each head has 128 numbers, not 64. Together its queries are 2,048 numbers wide.

> [!PAPER] Vaswani et al. (2017) · Section 3.2.2, Multi-Head Attention · page 5
> [![Section 3.2.2 of Attention Is All You Need: the sentence on attending to different representation subspaces, and the MultiHead equations highlighted](/img/attention/papers/vaswani-multihead.png)](/img/attention/papers/vaswani-multihead.png)
>
> **What it says:** "Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this." Then the two equations: the heads are computed separately, concatenated, and multiplied by $$W^O$$.
>
> **What it means:**
>
> "Averaging inhibits this" is the key phrase. Suppose "it" needs both the cat and the word just before it. One head must split its shares between them, and out comes a mix of the two. Two heads can bring back each of them whole.
>
> A "representation subspace" is the shorter list of numbers that one head works with. Each head projects the word into its own short list and compares words only there.

<details>
<summary>Multi-head attention in code, and the check against PyTorch</summary>

```python
class MultiHeadAttention(torch.nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.h, self.d = n_heads, d_model // n_heads          # number of heads, numbers per head
        self.Wq = torch.nn.Linear(d_model, d_model, bias=False)
        self.Wk = torch.nn.Linear(d_model, d_model, bias=False)
        self.Wv = torch.nn.Linear(d_model, d_model, bias=False)
        self.Wo = torch.nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):                                     # x: (batch, tokens, d_model)
        B, T, _ = x.shape
        split = lambda t: t.view(B, T, self.h, self.d).transpose(1, 2)   # cut into h heads
        q, k, v = split(self.Wq(x)), split(self.Wk(x)), split(self.Wv(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d)             # one score grid per head
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        A = torch.softmax(scores.masked_fill(mask, float("-inf")), -1)
        heads = A @ v
        return self.Wo(heads.transpose(1, 2).reshape(B, T, self.h * self.d))   # join and mix
```

One big matrix for all heads, cut into pieces, is the same as one small matrix for each head. PyTorch has its own attention function and its own multi-head layer. I gave all three the same weights, in 64-bit numbers and with the causal mask, and compared the results. (The attention function takes queries, keys and values that are already made.)

```text
our MHA vs F.scaled_dot_product_attention: max |diff| = 1.7e-16
our MHA vs torch.nn.MultiheadAttention:     max |diff| = 1.7e-16
```

The largest difference is $$1.7 \times 10^{-16}$$. That is the rounding error of 64-bit numbers.

</details>

## Why divide by √d?

The shrink step looks like a small detail. Without it, long vectors make softmax one-sided, and that can make learning harder. In our example, softmax would see the scores 4, 0, 2, 0. The share of "cat" would go from 0.61 to 0.85, and "mat" would drop to 0.12. With longer vectors the effect becomes extreme.

I measured it with 10,000 random queries, for four vector lengths. Each was scored against 64 random keys of its own. All numbers come from a normal distribution with mean 0 and spread 1. The *spread* is the standard deviation: how far a score usually is from the average.

| Vector length d | Spread of the scores | Top share without ÷√d | Top share with ÷√d |
|---|---|---|---|
| 16 | 4.0 | 0.576 | 0.107 |
| 64 | 8.0 | 0.796 | 0.108 |
| 256 | 16.0 | 0.896 | 0.107 |
| 1,024 | 32.0 | 0.950 | 0.108 |

{{FIG:p1_scaling|For each random query, take the largest of its 64 shares. Each point is the average of those winners over 10,000 queries. Without the division it climbs towards 1. With the division it stays level.}}

At $$d = 1{,}024$$, one *random* key takes 95% of the attention on average, although nothing here means anything. With the division, the top share stays near 0.107 at every length.

### Why a lopsided softmax slows the learning

Imagine that you push one score up a little. How much does its own share move? That reaction is the *slope* of softmax. Training computes such slopes to decide how to change the model.

$$
\frac{\partial a_i}{\partial s_i} = a_i\,(1 - a_i)
$$

Here $$a_i$$ is the share of word $$i$$ and $$s_i$$ is its score. Now put numbers in:

| Share $$a_i$$ | Slope | Push the score up by 0.01, and the share grows by about |
|---|---|---|
| 0.5 | 0.5 × 0.5 = **0.25** | 0.0025 |
| 0.95 | 0.95 × 0.05 = **0.0475** | 0.0005 |
| 0.999 | 0.999 × 0.001 = **0.001** | 0.00001 |

The other shares move too, because the total must stay 1. One equation covers both cases:

$$
\frac{\partial a_i}{\partial s_j} = a_i\,(\delta_{ij} - a_j)
$$

It says how much share $$i$$ moves when score $$j$$ moves. The symbol $$\delta_{ij}$$ is 1 when $$i$$ and $$j$$ are the same word, and 0 otherwise. With shares 0.5 and 0.5, pushing the second score moves the first share by 0.5 × (0 − 0.5) = −0.25 per unit. What one word gains, the other loses.

So when one word has nearly everything, no score has much effect. The queries and keys then get almost no training signal. (The value of the winner still learns, because it does not go through softmax.)

{{SK:a1_lopsided|In short: with balanced shares a small push moves the result. With one winner at 0.999 the same push does almost nothing, so training has nothing to work with.}}

### Where √d comes from

A score is a sum of $$d$$ products. The more random terms you add, the further the sum can drift from zero. The **variance** measures this: it is the average squared distance from the mean, and the spread is its square root.

Suppose all numbers in $$q$$ and $$k$$ are random and independent, with mean 0 and variance 1. One product then has

$$
\begin{aligned}
\mathbb{E}[q_i k_i] &= \mathbb{E}[q_i]\,\mathbb{E}[k_i] = 0 \\
\operatorname{Var}(q_i k_i) &= \mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1 \cdot 1 = 1
\end{aligned}
$$

Here $$\mathbb{E}$$ is the average and $$\operatorname{Var}$$ the variance. The averages split into two factors because $$q_i$$ and $$k_i$$ are independent. The variances of independent terms add up, so the whole score has

$$
\begin{aligned}
\operatorname{Var}(q \cdot k) &= \sum_{i=1}^{d} \operatorname{Var}(q_i k_i) = d \\
\text{spread}(q \cdot k) &= \sqrt{d}
\end{aligned}
$$

For $$d$$ = 16, 64, 256 and 1,024 that gives 4, 8, 16 and 32, the spreads we measured above. Divide the score by $$\sqrt{d}$$, and the variance is divided by $$d$$:

<!--EQ: Why the square root of d | Brings the spread of a score back to 1, whatever the length of the vectors.-->
$$
\operatorname{Var}\!\left(\frac{q \cdot k}{\sqrt{d}}\right) = \frac{d}{d} = 1
$$

The spread is 1 again, whatever the length.

The paper gives both reasons in one sentence and one footnote.

> [!PAPER] Vaswani et al. (2017) · Section 3.2.1 · page 4
> [![The paragraph of Attention Is All You Need explaining that large dot products push softmax into regions with extremely small gradients](/img/attention/papers/vaswani-why-sqrt.png)](/img/attention/papers/vaswani-why-sqrt.png)
> [![Footnote 4 of Attention Is All You Need: the dot product of two random vectors has mean 0 and variance d_k](/img/attention/papers/vaswani-footnote.png)](/img/attention/papers/vaswani-footnote.png)
>
> **What it says:** For large $$d_k$$ the dot products "grow large in magnitude", pushing softmax into regions with "extremely small gradients". Footnote 4 gives the reason: for random $$q$$ and $$k$$, the dot product has mean 0 and variance $$d_k$$.
>
> **What it means:**
>
> A *gradient* is the training signal, built from slopes like the one above. The footnote is our calculation of the variance.
>
> Note the word "suspect" in the paper. The authors gave an argument, not a measurement. The table above measures the first half of it: how lopsided softmax becomes.

[The maths of scaling and gradients](attention-maths-scaling-and-gradients.md) gives the full proof with its conditions, and then follows the training signal back through every matrix of the layer.

## A newer fix: bring queries and keys to one length

The argument above assumes numbers with a spread of 1. That is a simple picture of the start of training. Later the weights grow, and the scores can grow with them, whatever you divide by.

Researchers met this on the way to ViT-22B, an image model with 22 billion weights. In a model of about 8 billion weights, the loss suddenly exploded after a few thousand steps. The cause was the scores. The fix is **QK normalisation**: normalise each query and each key just before the dot product.

ViT-22B used LayerNorm. Most language models use *RMSNorm*. It divides a vector by the typical size of its numbers, and then multiplies each number by a learned factor:

$$
\operatorname{RMSNorm}(q) = g \odot \frac{q}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} q_i^2}}
$$

Here $$q$$ is a query with $$d$$ numbers, and $$g$$ holds the $$d$$ learned factors. They start at 1. The sign $$\odot$$ says: multiply number by number. (Real code adds a tiny constant under the root, so that it never divides by 0.)

By hand, take $$q$$ = [3, 4] and $$g$$ = [1, 1]. The mean of the squares is (9 + 16) ÷ 2 = 12.5, and its root is 3.54. So the result is [0.85, 1.13]. Now take a query that is ten times as long, [30, 40]. The root is 35.4, and the result is [0.85, 1.13] again.

{{SK:a1_qknorm|In short: with factors of 1, only the direction of a query is left after the normalisation. A query that grew ten times gives the same scores as before.}}

Attention then uses the normalised vectors, with the mask $$M$$ as before:

<!--EQ: Attention with QK normalisation | Keeps the scores in range even when the weights grow during training.-->
$$
\operatorname{softmax}\!\left(\frac{\operatorname{Norm}(Q)\,\operatorname{Norm}(K)^\top}{\sqrt{d}} + M\right) V
$$

With $$g = 1$$ every vector has the length $$\sqrt{d}$$. A dot product is never larger than the product of the two lengths, so it is at most $$d$$. After the division a score is at most $$\sqrt{d}$$. For heads of 128 numbers that is 11.3. Only the learned factors can make it larger.

> [!PAPER] Dehghani et al. (2023), Scaling Vision Transformers to 22 Billion Parameters · Section 2 · page 2
> [![The paragraph on QK normalisation in the ViT-22B paper, with the sentences on divergent loss and extremely large attention logits highlighted](/img/attention/papers/p1-vit22b-qknorm.png)](/img/attention/papers/p1-vit22b-qknorm.png)
>
> **What it says:** The training loss of models with about 8 billion weights diverged after a few thousand steps. The cause was "extremely large values in attention logits", which gave almost one-hot attention weights. Normalising the queries and the keys before the dot product solved it.
>
> **What it means:**
>
> A *logit* is a score before softmax, and *one-hot* means that one share is 1 and all others are 0. This is the one-sided softmax from above, now seen in real training. Here it is a measured failure, not only a suspicion.
>
> The idea is older. Henry et al. (2020) normalised queries and keys for translation, and replaced the division by √d with one learned factor.

Qwen3, Gemma 3 and OLMo 2 all do this, and their reports and their code confirm it. They differ in details. Qwen3 and Gemma 3 normalise the piece of each head. OLMo 2 normalises the whole query first and then cuts it into heads.

I looked at the size of the scores on our sentence, without the sign and after the division. In Qwen2.5-0.5B, without the normalisation, the largest was **1,627**, in the first layer. In Qwen3-0.6B, which has it, the largest was **47**. In a typical layer the two are close: the median of the largest scores is 15 and 18. These are two different models, so the test shows the size of the outliers and not the effect of one change.

Now look at the picture at the top of this page again. Its $$d_k$$ is our $$d_{\text{head}}$$, the count of numbers in one key of one head. Its lower row leaves out two steps. QK normalisation comes before the scores, and the mask is added just before softmax.

## Summary

- **Several heads** run side by side on short pieces of the numbers. $$W_o$$ mixes their answers, and the layer is a sum with one separate piece from each head.
- While $$h \times d_{\text{head}} = d_{\text{model}}$$, the number of heads changes neither the weights, $$4\,d_{\text{model}}^2$$, nor the multiplications for the scores. More heads mean more patterns.
- Take two random vectors of $$d$$ independent numbers, with mean 0 and variance 1. Their dot product has variance $$d$$. **Dividing by √d** brings the spread back to 1. Without it, one random key took 95% of the attention at $$d = 1{,}024$$.
- **QK normalisation** keeps the scores in range later in training, when the weights have grown.

**Next:** [What real heads learn](attention-what-real-heads-learn.md) opens a trained model and looks at all of its 336 heads.

## References

1. A. Vaswani et al. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
2. M. Dehghani et al. [*Scaling Vision Transformers to 22 Billion Parameters*](https://arxiv.org/abs/2302.05442). ICML 2023.
3. A. Henry et al. [*Query-Key Normalization for Transformers*](https://arxiv.org/abs/2010.04245). 2020.
4. Qwen Team. [*Qwen3 Technical Report*](https://arxiv.org/abs/2505.09388) and the [configuration of Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json). 2025.
5. Gemma Team. [*Gemma 3 Technical Report*](https://arxiv.org/abs/2503.19786). 2025.
6. OLMo Team. [*2 OLMo 2 Furious*](https://arxiv.org/abs/2501.00656). 2024.
7. The code that applies the normalisation in [Qwen3](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py), [Gemma 3](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma3/modeling_gemma3.py) and [OLMo 2](https://github.com/huggingface/transformers/blob/main/src/transformers/models/olmo2/modeling_olmo2.py).
8. The measurements: [`part1_attention.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part1_attention.py) and [`part1_heads.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part1_heads.py).

<!--PAGE
slug: attention-what-real-heads-learn
title: "What Real Attention Heads Learn"
description: "Inside a real model: heads that rest, copy and look things up, what happens when you remove them, and what a picture of attention does not prove."
-->

<figure class="wide-scroll"><a class="pp-zoom" href="/img/attention/part1-real-heads-flow.png" title="Click to enlarge"><img src="/img/attention/part1-real-heads-flow.png" width="2576" height="1105" alt="What real heads learn, as a flow chart. The same context goes to three kinds of heads: one that looks at the first token, the attention sink; a copying head; and one that links or looks up an earlier token. Only the copying head goes on to a test: its output is set to zero, and the impact is compared with removing random heads. Two notes: attention maps show where a head looks, not necessarily what it contributes, and redundant heads can mask the importance of a single head." /></a><figcaption>The path of this page. Three kinds of heads read the same words, and the copying heads are put to the test: set their output to zero and see what breaks. Removing a part to test it is called ablation.</figcaption></figure>

I wrote 50 random tokens, pure nonsense, and then the same 50 again. On the first copy Qwen2.5-0.5B guesses worse than blind chance. On the second copy it gives the right token a typical probability of 0.69. Then I switched off 8 of its 336 heads, and that number fell to **0.003**.

So heads have jobs. This page finds some of them in a trained model, and tests them. It builds on [many heads](attention-many-heads.md).

> [!TIP] The whole idea in one minute
> Nobody tells a head what to look for, but the same habits appear in many models. Some heads rest on the first word. Some look one word back. Some link a pronoun to a noun, and some copy what came next the last time. A picture of the shares is a clue. To learn what a head *does*, switch it off and measure what breaks.

## What real attention heads learn

Random matrices show *how* attention works. To see *what* it does, look inside a trained model. Qwen2.5-0.5B has 24 layers with 14 heads each, so **336 heads**. I gave it our sentence and read the weights of all of them. Then I searched for three patterns, and for each pattern I show the head where it is strongest. (Layers and heads are counted from 0.)

One difference from the earlier pages: in each layer of this model, 14 query heads share 2 sets of keys and values. [Grouped-query attention](attention-gqa.md) explains why. Each head still has its own pattern of attention.

{{SCENE:attn_heads|Three real heads read the same sentence. Each row is one word that looks back, and the height of a tower is the share it gives to an earlier word. Weights read from Qwen2.5-0.5B.}}

**A head that rests on the first word.** In layer 11, head 7, every word gives almost all of its attention to "The". This is common. On this sentence, **68% of the heads** give more than half of their attention to the first token, as an average over the later words.

Shares must add up to 1, so a head must look *somewhere*, even when it finds nothing useful. Trained models learn to park the spare attention on the first token, which every word can see. Xiao et al. (2023) named it an **attention sink**.

**A head that looks one word back.** Layer 8, head 7 gives on average **84%** to the word just before. Heads like this help a model to copy and to notice patterns.

**A head that points back to an earlier noun.** In layer 5, head 5, "it" gives **83%** to "cat". One sentence could be luck, so I tested the same head on six new ones.

| Sentence, with the tested word in bold | It looks most at |
|---|---|
| The dog chased the ball because **it** was bored. | **dog**, 0.90 |
| The trophy did not fit in the suitcase because **it** was too big. | **trophy**, 0.62 |
| My sister bought a new car and **she** loves driving it. | **sister**, 0.86 |
| The engineers fixed the server after **it** crashed twice. | **server**, 0.40 |
| The scientist published the paper because **she** was proud of it. | **scientist**, 0.78 |
| The children ate the cake because **they** were hungry. | **children**, 0.72 |

Six out of six, but be careful with that result. A simple rule also gets six of six: "take the first noun that fits in number". ("The engineers" are many, so "it" must be the server.)

The first sentence holds a warning too. In this same head, "sat" gives **97%** to "cat", even more than "it" does, and "sat" is a verb. So the head does more than link pronouns. High weights show where a head looks. They do not prove what it understood.

The head also cannot use the end of the sentence. Read "The trophy did not fit in the suitcase because it was too **big**", and then again with "too **small**". The meaning of "it" changes. But at "it" the model has read the same words both times, so the shares at "it" are the same, and they stay the same.

The model can use the extra word only later, at "big" or "small", when it builds the vectors of those words.

{{SK:a1_heads|In short: the same sentence, read by three heads with three different questions. Weights from Qwen2.5-0.5B.}}

<details>
<summary>The three heads as flat maps, with every weight</summary>

{{FIG:p1_real|Three real heads from Qwen2.5-0.5B: the attention sink, the previous-token head and the head that links "it" to "cat". A darker cell is a larger share.}}

</details>

Other researchers found the same kinds of heads in other models.

> [!PAPER] Clark, Khandelwal, Levy, Manning (2019), What Does BERT Look At? · Figure 5 · page 5
> [![The coreference row of Figure 5 of the Clark et al. paper: BERT head 5-4 links pronouns such as she and her to the noun they refer to](/img/attention/papers/clark-coref.png)](/img/attention/papers/clark-coref.png)
>
> **What it says:** Head 5-4 (layer 5, head 4) links "coreferent mentions" to their antecedents: "she" and "her" point back to "Kim", "negotiations" points back to "talks". It gets the right antecedent 65.1% of the time. In other heads of the same figure, objects point to their verb (86.8%) and words like "the" point to their noun (94.3%).
>
> **What it means:**
>
> Two mentions are *coreferent* when they name the same thing, and the *antecedent* is the earlier one. So this is a relative of our third head, found in BERT, a model from 2018 that was trained in another way.
>
> Finding such heads again and again suggests that transformers discover them because they are useful, and not by accident.

> [!PAPER] Xiao et al. (2023), Efficient Streaming Language Models with Attention Sinks · Figure 2 · page 3
> [![Figure 2 of the StreamingLLM paper: attention maps of Llama-2-7B where most layers put heavy attention on the first token](/img/attention/papers/xiao-sinks-figure.png)](/img/attention/papers/xiao-sinks-figure.png)
>
> **What it says:** The maps show Llama-2-7B's attention logits, the scores before softmax, averaged over 256 short sentences (red is high, blue is low). Layers 0 and 1 attend mostly to nearby tokens, the red diagonal. From layer 2 on, almost every head puts a lot of attention on the **first** token: the red column on the left.
>
> **What it means:**
>
> The red column is the attention sink, the same pattern as in 68% of the heads in our small model.
>
> It looks harmless. But a model breaks when you [cut off that first token](attention-3-sliding-window-sparse.md), and newer models have [a fix](attention-gated-deltanet-and-kda.md).

## Heads that copy what came next

The most famous habit needs a text that repeats itself. Write our sentence and begin it again: "The cat sat on the mat because it was tired. The cat". What comes next? A head that helps here is an **induction head**. It looks for an earlier copy of the present word, and it attends to the word that *followed*.

{{SK:a1_induction|In short: find the earlier copy of the present word, step one place to the right, and write what stands there.}}

Two heads work together. A head in an early layer looks one word back, so "sat" carries the note "I come after cat". Later, the induction head at the second "cat" asks "who comes after cat?", and the key of "sat" matches. [Induction heads in the paper series](/papers/transformer-circuits/part-6-induction-heads) takes this pair apart, weight by weight.

{{SCENE:attn_copy|Watch one word on the right. It finds the same word in the first copy, steps one word further, and looks there. In the list of random words, that is the word that comes next. In "Our sentence" the same head rests mostly on "The", and "sat" gets 0.33.}}

> [!PAPER] Olsson et al. (2022), In-context Learning and Induction Heads · page 6
> [![The definition of an induction head in Olsson et al.: prefix matching and copying on a repeated random sequence, both highlighted](/img/attention/papers/p1-olsson-definition.png)](/img/attention/papers/p1-olsson-definition.png)
>
> **What it says:** An induction head has two properties on a repeated sequence of random tokens. It attends back to tokens that *followed* the present token before (prefix matching). And its output raises the score of the token it attends to (copying).
>
> **What it means:**
>
> Random tokens make a fair test, because only copying can help.
>
> The authors saw these heads appear suddenly, early in training. In the same short period the models became much better at using the earlier text: late tokens got easier to guess than early ones. For small models made only of attention, the paper gives strong evidence that the heads cause this. For large models it says that the evidence is weaker.

### Finding them in our model

Give the model a list of $$T$$ random tokens twice. In the second copy, a token at place $$i$$ had its first copy at $$i - T$$, and the token after that copy stands at $$i - T + 1$$. The score of a head is its average share for exactly that place:

<!--EQ: Induction score | Finds the heads that attend to what came after the last copy of a token.-->
$$
\text{score} = \frac{1}{T} \sum_{i=T+1}^{2T} a_{i,\; i-T+1}
$$

Here $$a_{i,j}$$ is the share that token $$i$$ gives to token $$j$$. By hand, take the list A B C A B C, so $$T = 3$$. The second B stands at place 5. The place to look at is 5 − 3 + 1 = 3, and there stands C, the token that came after B. If the three rows of the second copy give 0.9, 0.8 and 0.7 to the right place, the score is 0.8.

I used 16 lists of $$T = 50$$ random tokens. In Qwen2.5-0.5B, **14 of the 336 heads score above 0.5**. The strongest is layer 16, head 3, with 0.98, and the median of all heads is 0.01. The strongest head that looks one word back is layer 8, head 7, the one from our sentence. The first strong induction heads follow soon after, in layers 9 and 11. GPT-2 has 7 such heads out of 144, and the best one scores 0.93. With lists of 30 or 80 tokens the same heads find the place again, with scores of 0.49 or more.

Finding the place is half of the definition. Copying is the other half, so I also read what each of the 14 heads writes. Three heads of layer 16 (heads 7, 9 and 12) put the right token among their ten strongest votes, out of all tokens, in 59% to 67% of the places. The heads in layers 9 and 11 do not vote for it directly, and two heads in layer 23 even vote against it. So all 14 look at the right place, but they do different things there.

{{FIG:p1_induction|Layer 16, head 3, on eight common words in a random order, written twice. In the second half each word looks at the word that followed its first copy: "river" at "stone", "stone" at "green".}}

And our sentence? After "The cat", the model gives "sat" a probability of 0.007. After the whole sentence and then "The cat", it is **0.44**. At this second "cat" the same head gives 0.33 to "sat", and 0.62 rests on the first token.

## Switch a head off

A pattern is a hint. The real test is to set the head's piece of the output to zero and measure again.

Without any change, the loss on the first copy is 14.08, and on the second copy it is 0.37. (The loss is $$-\ln p$$, so 0.37 means a typical probability of $$e^{-0.37} = 0.69$$. A blind guess among the model's 151,936 outputs would give 11.93.) Now remove the strongest induction heads:

| Heads removed | Loss on the second copy | The same number of random other heads removed |
|---|---|---|
| 1 | 0.44 | 0.37 |
| 2 | 0.55 | 0.38 |
| 4 | 0.76 | 0.41 |
| 8 | **5.82** | 0.71 |
| 16 | **9.66** | 0.70 |

The last column is an average over five random choices. With 8 or 16 heads, single choices lie between 0.34 and 1.47.

{{SK:a1_prune|In short: the model has spare copies of this skill. It survives the loss of four heads, and it breaks down when eight are gone.}}

Note the first rows. Remove the single best head, and almost nothing happens. Others look at the same place and probably step in. So "this head can go" does not mean "this head does nothing".

This is the test from the picture at the top of the page. The copying heads there are the induction heads here.

### How many heads can go?

Michel et al. (2019) removed heads from finished models. A translation model lost up to 20% of its heads, and BERT up to 40%, with no noticeable harm. Removing half of the heads of BERT made it up to 17.5% faster. But beyond some point the quality fell sharply.

> [!PAPER] Voita et al. (2019), Analyzing Multi-Head Self-Attention · Abstract · page 1
> [![The abstract of Voita et al. with the result that pruning 38 of 48 encoder heads costs only 0.15 BLEU highlighted](/img/attention/papers/p1-voita-abstract.png)](/img/attention/papers/p1-voita-abstract.png)
>
> **What it says:** In an English to Russian model, "pruning 38 out of 48 encoder heads results in a drop of only 0.15 BLEU". The heads with a clear job were the last to be removed.
>
> **What it means:**
>
> BLEU is a score for translations from 0 to 100, so 0.15 is very little. Here the model kept training while its heads were being removed, so the others could take over their work.
>
> Many heads in training give many chances to find a useful habit. Few may be enough afterwards.

### Heads that look things up

Wu et al. (2024) looked for the heads that fetch a fact from a long text. They hid one sentence in up to 50,000 tokens of other text and asked for it. A **retrieval head** is one whose strongest share often falls on the very token that the model is writing, averaged over many tests:

$$
\text{retrieval score} = \frac{|g \cap k|}{|k|}
$$

Here $$k$$ is the set of tokens in the hidden sentence, and $$g$$ is the set of tokens that the head pointed at while the model wrote them. The bars count the members of a set, and $$g \cap k$$ holds the tokens that are in both.

If the sentence has 10 tokens and the head pointed at 9 of them at the right moment, the score is 0.9.

> [!PAPER] Wu et al. (2024), Retrieval Head Mechanistically Explains Long-Context Factuality · Figure 1 · page 2
> [![Figure 1 of Wu et al.: with the top 20 retrieval heads masked the accuracy is 63.6, with 20 random heads masked it is 94.7](/img/attention/papers/p1-wu-figure1.png)](/img/attention/papers/p1-wu-figure1.png)
>
> **What it says:** The model is a Llama 2 7B made for long texts. With its 20 best retrieval heads masked, it finds the hidden sentence in 63.6% of the tests. With 20 random heads masked, it is 94.7%.
>
> **What it means:**
>
> The paper reports that fewer than 5% of the heads do this work. Without them the model still writes fluent sentences, but it invents the fact.
>
> So a cheaper form of attention can look fine on average and still fail at looking things up.

## Is attention an explanation?

It is tempting to read a picture of attention as the *reason* for an answer. Two papers of 2019 argue about exactly this.

First, the arithmetic behind the doubt. Other shares can give the same sum of values:

<!--EQ: Two maps, one answer | Shows why a pattern of attention does not have to be the only explanation of an output.-->
$$
\begin{gathered}
\sum_{j} a_j v_j = \sum_{j} a'_j v_j \\
\text{whenever} \quad \sum_{j} (a_j - a'_j)\, v_j = 0
\end{gathered}
$$

Here $$a_j$$ and $$a'_j$$ are two different lists of shares for the same values $$v_j$$. By hand: three words hold the values 1, 2 and 3. Shares of 0.45, 0.10 and 0.45 give 0.45 + 0.20 + 1.35 = 2. Shares of 0.05, 0.90 and 0.05 give 0.05 + 1.80 + 0.15 = 2 as well.

{{SK:a1_same|In short: one map points at the first and the last word, the other at the middle. The layer hands over the same answer.}}

> [!PAPER] Jain and Wallace (2019), Attention is not Explanation · Figure 1 · page 1
> [![Figure 1 of Jain and Wallace: two different attention maps over the same movie review that give the same prediction](/img/attention/papers/p1-jain-figure1.png)](/img/attention/papers/p1-jain-figure1.png)
>
> **What it says:** A model reads a bad movie review. Its attention is on "waste". The authors built other shares that point at "was" instead, and the prediction stays 0.01. They conclude that attention weights "should not be treated as" explanations.
>
> **What it means:**
>
> If both maps give the same answer, you cannot say that the model decided *because of* "waste". Most models in this paper are small recurrent networks with one attention layer, not transformers. The warning still applies to any picture of shares.

Wiegreffe and Pinter (2019) answered with the title *Attention is not not Explanation*. The false maps were searched for one review at a time, while the real shares come from a part that was trained with the rest of the model. It was difficult to train one whole model whose shares stay far from the real ones. And attention can be *an* explanation, they write, and "not *the* explanation".

So use the picture to form a guess. Then change something, a word or a head, and measure.

## Cancelling the noise: differential attention

Softmax gives every visible word a share above zero. In a long text, thousands of tiny shares for useless words add up. Ye et al. (2024) call this *attention noise*. They cancel it as headphones cancel the sound of an engine: measure twice and subtract.

<!--EQ: Differential attention | Subtracts a second attention map, so that shares on useless words cancel.-->
$$
\begin{aligned}
A_i &= \operatorname{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d}}\right), \quad i = 1, 2 \\
\text{DiffAttn}(X) &= (A_1 - \lambda A_2)\, V
\end{aligned}
$$

Each head has two sets of queries and keys, $$Q_1, K_1$$ and $$Q_2, K_2$$, so it makes two maps, $$A_1$$ and $$A_2$$. It has one set of values $$V$$. The number $$\lambda$$ is learned and says how much of the second map to subtract. It starts near 0.2 in the first layer and near 0.8 in deep layers.

By hand, with one useful word and two useless ones: map 1 is 0.5, 0.25, 0.25, and map 2 is 0.2, 0.4, 0.4. With $$\lambda = 0.5$$ the result is 0.40, 0.05, 0.05. The useful word had twice the share of a useless one, and now it has eight times.

{{SK:a1_diff|In short: the noise that both maps share becomes small. The word that only the first map likes is left. The results no longer add up to 1, and some can be negative.}}

A head now has two maps and values of twice the length. So the authors use half as many heads, and the size of the model stays nearly the same. Each head's output is also normalised, and without that step training became unstable. In their tests the method helps most when a fact must be found in a long text.

## Summary

- On our sentence, 68% of the heads in Qwen2.5-0.5B rest on the first token. One follows the previous token (84%). One gives 83% of the attention of "it" to "cat".
- **Induction heads** copy what came next the last time. On repeated random tokens, 14 of 336 heads look at the right place, and the strongest puts 0.98 of its attention there.
- Remove 4 of them, and the loss goes from 0.37 to 0.76. Remove 8, and it is 5.82. Random heads hardly matter.
- **Retrieval heads**, fewer than 5% of all heads, fetch facts from long texts.
- A map of attention is a clue. Different maps can give the same answer, so test a claim by changing the model or the text.

<details>
<summary>Run it yourself</summary>

The script that produced the three heads is [`code/attention/part1_attention.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part1_attention.py). The six-sentence test is [`part1_coref_check.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part1_coref_check.py), and the induction heads are in [`part1_heads.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part1_heads.py). They need Python with `torch` and `transformers`, and they download the models the first time (Qwen2.5-0.5B is about 1 GB).

```bash
pip install torch "transformers>=4.56"
python part1_attention.py      # writes results/part1.json
python part1_coref_check.py    # the six pronoun sentences
python part1_heads.py          # induction heads, and what breaks without them
```

To read a real model's attention weights, change one setting:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32, attn_implementation="eager")
ids = tok("The cat sat on the mat because it was tired.", return_tensors="pt").input_ids
with torch.no_grad():
    attentions = model(ids, output_attentions=True).attentions   # one tensor per layer: (batch, heads, tokens, tokens)
print(attentions[5][0, 5, 7, 1].item())   # layer 5, head 5, "it" (token 7) looks at "cat" (token 1): about 0.834
```

</details>

**Next:** [The cost and FlashAttention](attention-the-cost-and-flashattention.md) counts the work and the memory of all these heads, and shows how a GPU computes them without ever storing the table.

## References

1. Qwen Team. [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B).
2. K. Clark, U. Khandelwal, O. Levy, C. Manning. [*What Does BERT Look At? An Analysis of BERT's Attention*](https://arxiv.org/abs/1906.04341). 2019.
3. G. Xiao et al. [*Efficient Streaming Language Models with Attention Sinks*](https://arxiv.org/abs/2309.17453). ICLR 2024.
4. C. Olsson et al. [*In-context Learning and Induction Heads*](https://arxiv.org/abs/2209.11895). 2022.
5. P. Michel, O. Levy, G. Neubig. [*Are Sixteen Heads Really Better than One?*](https://arxiv.org/abs/1905.10650). NeurIPS 2019.
6. E. Voita et al. [*Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned*](https://arxiv.org/abs/1905.09418). ACL 2019.
7. W. Wu et al. [*Retrieval Head Mechanistically Explains Long-Context Factuality*](https://arxiv.org/abs/2404.15574). 2024.
8. S. Jain, B. C. Wallace. [*Attention is not Explanation*](https://arxiv.org/abs/1902.10186). NAACL 2019.
9. S. Wiegreffe, Y. Pinter. [*Attention is not not Explanation*](https://arxiv.org/abs/1908.04626). EMNLP 2019.
10. T. Ye et al. [*Differential Transformer*](https://arxiv.org/abs/2410.05258). ICLR 2025.

<!--PAGE
slug: attention-the-cost-and-flashattention
title: "What Attention Costs, and How FlashAttention Computes It"
description: "Twice the text means four times the comparisons. Count the cost by hand, then see how blocks and a running sum remove the huge table from memory."
-->

I ran the attention equation with 8 heads over 8,192 tokens on my laptop, written out step by step. It took 332 milliseconds and **4,241 MiB** of extra memory. Then I called PyTorch's own version. The same answer came after 73 milliseconds, with **21 MiB**.

Both did the same mathematics. The difference is a trick called FlashAttention, and this page works it out by hand. But first comes the bill itself, because the rest of the series is about making it smaller.

The page builds on [the equation for a whole text](attention-all-words-at-once.md) and on [many heads](attention-many-heads.md).

> [!TIP] The whole idea in one minute
> Attention compares every word with every word, so twice the text gives four times the comparisons. When a model writes, it also keeps two lists of numbers for each word it has read. The table of shares is large, and a GPU loses most of its time by carrying it to memory and back. FlashAttention never stores the table. It takes the words in blocks and keeps a running sum. The answer is the same.

## The cost that every other page tries to cut

Attention has two bills, and both grow with the length of the text.

**Work.** There is one score for each pair of words, and each score takes one multiplication for each number in the vectors. For $$n$$ words and $$h$$ heads with $$d_{\text{head}}$$ numbers per key, the scores of one layer need

<!--EQ: Multiplications for the scores | Shows that the work grows with the square of the text.-->
$$
\begin{aligned}
\text{multiplications} &= n^2 \times h \times d_{\text{head}} \\
&= n^2 \times d_{\text{model}}
\end{aligned}
$$

Our four words with vectors of 4 need 4² × 4 = 64. With 1,000 words and 512 numbers per word it is 1,000² × 512 = 512 million, in every layer. With 2,000 words it is 2,048 million. (The mask hides about half of the pairs, but the growth stays the same.)

The attention layer does more than score. Mixing the values takes $$n^2 \times h \times d_v$$ multiplications, where $$d_v$$ is the count of numbers in one value. In our worked example that is 4² × 1 × 2 = 32. In most models values are as long as keys, so mixing costs the same $$n^2 \times d_{\text{model}}$$ again. The four matrices $$W_q$$, $$W_k$$, $$W_v$$ and $$W_o$$ cost $$d_{\text{model}}^2$$ each for every word:

<!--EQ: Work of a whole attention layer | Adds the scores, the mixing and the four matrices.-->
$$
\text{attention layer} \approx 2\, n^2\, d_{\text{model}} + 4\, n\, d_{\text{model}}^2
$$

With 1,000 words and 512 numbers, that is 1,024 million + 1,049 million. With 2,000 words it is 4,096 million + 2,097 million, about 3 times as much in total. The first part grows with the square, so it takes over as the text gets longer. (Both formulas assume $$h \times d_{\text{head}} = d_{\text{model}}$$, as in the first transformer.)

{{SK:a1_cost|In short: attention fills a grid with a cell for every pair of words. Double the text and the grid has four times as many cells.}}

**Memory.** A model reads your question in one go, all rows of the grid together. Then it writes the reply one word at a time, and each new word needs only one new row. With 1,000 words before it, that is about 1,000 scores per head.

That row needs the keys and values of all earlier words. The model keeps them, so it does not have to compute them again. This store is the **KV cache**, and each token adds

<!--EQ: KV cache per token | Counts the bytes that every word leaves behind while a model writes.-->
$$
\text{bytes per token} = 2 \times L \times h \times d_{\text{head}} \times b
$$

The 2 counts one key and one value, $$L$$ is the number of layers, and $$b$$ is the bytes per number.

A toy model first, with 1 layer, 2 heads of 4 numbers, and 2 bytes per number. It needs 2 × 1 × 2 × 4 × 2 = **32 bytes** per token.

Now Llama 2 7B, with 32 layers, 32 heads of 128 numbers, and 2 bytes per number. It needs 2 × 32 × 32 × 128 × 2 = **524,288 bytes** per token.

| Llama 2 7B has read | KV cache |
|---|---|
| 1 token | 512 KiB |
| 1,024 tokens | 512 MiB |
| 4,096 tokens, its limit | **2 GiB** |

[The KV cache](llm-inference-2-kv-cache.md) in the Inference section follows those bytes on a real GPU.

Here every head has its own keys and values. In many newer models, Qwen2.5 among them, heads share them. Then $$h$$ counts only the key/value heads. That is the subject of [grouped-query attention](attention-gqa.md).

> [!PAPER] Vaswani et al. (2017) · Section 4, Why Self-Attention · page 6, Table 1
> [![Table 1 of Attention Is All You Need comparing self-attention, recurrent and convolutional layers, with the self-attention row highlighted](/img/attention/papers/vaswani-table1.png)](/img/attention/papers/vaswani-table1.png)
>
> **What it says:** Self-attention costs $$O(n^2 \cdot d)$$ per layer, but needs only $$O(1)$$ sequential steps, and any two tokens are connected in $$O(1)$$ steps. A recurrent layer costs $$O(n \cdot d^2)$$ but needs $$n$$ steps one after another. In it, information between distant tokens must pass through $$O(n)$$ steps.
>
> **What it means:**
>
> $$O(\cdot)$$ says how a cost grows and leaves out fixed factors. $$O(n^2)$$ is our four-times rule, and $$O(1)$$ means that the number of steps does not grow with the length.
>
> The table is the whole trade. No waiting for the word before means that training runs in parallel, and that is why transformers won. The price is $$n^2$$. It was small for sentences, and it became large when texts grew to 100,000 tokens.

The rest of the series cuts one of the two bills, or both:

| Pages | Idea | What it cuts |
|---|---|---|
| [Sharing and compressing](attention-2-mqa-gqa-mla.md) | MQA, GQA, MLA | **memory**: each token stores fewer or smaller keys and values |
| [Looking at less](attention-3-sliding-window-sparse.md) | sliding-window and sparse attention | **work**, and often memory: each token looks at fewer tokens |
| [A memory of fixed size](attention-4-linear-hybrid.md) | linear attention, Gated DeltaNet, hybrids | **both**: most layers stop keeping a memory that grows |

## FlashAttention: the same answer without the table

Those methods change what attention computes. FlashAttention (Dao et al., 2022) changes only *how* it is computed. The common libraries, PyTorch among them, now do this for you.

A GPU has a large memory that is slow and a tiny one that is fast. On the A100 of the paper, the large one holds 40 GB and delivers 1.5 TB per second. The fast one sits on the chip, holds 20 MB in total, and delivers 19 TB per second.

The usual program computes all scores and writes the table to the slow memory. It reads the table back for softmax, writes the shares, and reads them again to mix the values. The arithmetic is quick. The carrying is not.

{{SK:a1_twomem|In short: the table of scores is far too large for the fast memory. FlashAttention makes one small block of it there, uses it, and throws it away.}}

### Softmax in blocks, by hand

A block is easy for the scores and for the mix. Softmax is the problem, because it divides by a sum over the *whole* row. How can you divide before you have seen the rest?

You do not. Keep three things for each row: the largest score so far $$m$$, the sum of powers so far $$\ell$$, and the mix so far $$o$$, not yet divided. When a new block arrives, join the two:

<!--EQ: Softmax in blocks | Joins two parts of a row, so that attention never needs the whole table.-->
$$
\begin{aligned}
m &= \max(m_1, m_2) \\
\ell &= e^{m_1 - m}\,\ell_1 + e^{m_2 - m}\,\ell_2 \\
o &= e^{m_1 - m}\,o_1 + e^{m_2 - m}\,o_2 \\
z &= o / \ell
\end{aligned}
$$

The marks 1 and 2 stand for the part that is done and the new block. Inside one part, every score $$s_j$$ enters as $$e^{s_j - m_1}$$, or $$e^{s_j - m_2}$$ in the new block. So $$\ell_1$$ is the sum of these powers, and $$o_1$$ is the sum of the powers times the values. The last line is done once, after the last block.

Why subtract the largest score? Because $$e^{100}$$ does not fit into the small number formats that GPUs use, and $$e^{s - m}$$ is never above 1. It changes nothing in the result, because the same factor stands above and below the line.

Now take the worked example: "it" has the scores 2, 0, 1, 0 for cat, sat, mat and it. The values are [10, 0], [0, 0], [0, 10] and [0, 0].

| | Block 1: cat, sat | Block 2: mat, it |
|---|---|---|
| Largest score | 2 | 1 |
| Powers | $$e^0 = 1$$ and $$e^{-2} = 0.135$$ | $$e^0 = 1$$ and $$e^{-1} = 0.368$$ |
| Sum $$\ell$$ | 1.135 | 1.368 |
| Mix $$o$$ | [10, 0] | [0, 10] |

Join them. The largest score is 2. Block 1 keeps its numbers, because $$e^{2-2} = 1$$. Block 2 shrinks by $$e^{1-2} = 0.368$$, so its sum becomes 0.503 and its mix [0, 3.68]. Together the sum is 1.64 and the mix is [10, 3.68]. Divide, and the answer is **[6.1, 2.2]**, as on [the first page](attention-1-self-attention.md#mix-add-up-the-values).

{{SK:a1_running|In short: two blocks, one running sum, and one division at the end. The four shares were never in memory together.}}

{{SCENE:attn_blocks|The first eight words of our sentence in one real head. "Whole table" keeps 64 cells. "In blocks" holds 16 at a time, and the green sums at the side keep all that is needed.}}

In code, the running sum is one loop:

```python
def attention_in_blocks(q, k, v, B):
    """The causal answer for all rows of q, with B keys at a time."""
    T, d = q.shape
    m = torch.full((T, 1), float('-inf'), dtype=q.dtype)        # largest score so far
    l = torch.zeros(T, 1, dtype=q.dtype)                        # sum of powers so far
    o = torch.zeros(T, v.shape[1], dtype=q.dtype)               # mix so far
    for j in range(0, T, B):
        s = q @ k[j:j + B].T / math.sqrt(d)                     # one block of scores
        future = torch.arange(T)[:, None] < torch.arange(j, min(T, j + B))
        s = s.masked_fill(future, float('-inf'))
        new = torch.maximum(m, s.max(-1, keepdim=True).values)
        p, old = torch.exp(s - new), torch.exp(m - new)         # rescale
        o, l, m = old * o + p @ v[j:j + B], old * l + p.sum(-1, keepdim=True), new
    return o / l
```

On 1,000 random tokens, in 64-bit numbers, this agrees with the whole-table version to $$8 \times 10^{-16}$$. So the method is exact, up to rounding. It is not an approximation. A block that holds only future words adds nothing. The real program skips such blocks, cuts the queries into blocks too, and has its own backward pass.

### Why this needs fewer trips to memory

Count the numbers that travel between the slow and the fast memory. Let $$N$$ be the number of tokens, $$d$$ the numbers per head, and $$M$$ how many numbers fit into the fast memory.

The usual way reads the inputs, about $$Nd$$ numbers, and moves the table, about $$N^2$$. In blocks, one load of keys and values fills the fast memory, so there are about $$Nd/M$$ loads. For each load, all queries must pass by once, and that is $$Nd$$ numbers:

<!--EQ: Memory traffic of FlashAttention | Compares how many numbers travel between slow and fast memory.-->
$$
\begin{aligned}
\text{whole table:} &\quad \Theta(Nd + N^2) \\
\text{in blocks:} &\quad \frac{Nd}{M} \times Nd = \Theta\!\left(\frac{N^2 d^2}{M}\right)
\end{aligned}
$$

The sign $$\Theta$$ says "grows like this". It leaves out fixed factors, so the results below compare growth. They are not real counts of memory accesses. A tiny case: $$N = 8$$, $$d = 2$$ and $$M = 8$$ give 16 + 64 = 80 against 64 × 4 ÷ 8 = 32.

A real one: $$N$$ = 4,096, $$d$$ = 64 and $$M$$ = 50,000 numbers, which is 100 KB in 16-bit numbers. That gives 17.0 million against 1.37 million, a ratio of 12. The gain comes from $$d^2$$ being much smaller than $$M$$: 4,096 against 50,000. On a real GPU the paper measured **9 times** less traffic, as you will see below.

> [!PAPER] Dao et al. (2022), FlashAttention · Section 3.2, Theorem 2 · page 6
> [![Theorem 2 of the FlashAttention paper with the number of memory accesses of standard attention and of FlashAttention](/img/attention/papers/p1-flash-theorem2.png)](/img/attention/papers/p1-flash-theorem2.png)
>
> **What it says:** Standard attention needs $$\Theta(Nd + N^2)$$ accesses to the slow memory (HBM), and FlashAttention needs $$\Theta(N^2 d^2 M^{-1})$$. The paper also proves that no exact method can do better for all sizes $$M$$.
>
> **What it means:**
>
> Look at what is *not* in the theorem: the number of multiplications. That still grows with $$N^2 d$$. FlashAttention leaves the growth of the work alone and cuts the carrying.

> [!PAPER] Dao et al. (2022) · Section 3.2, Figure 2 · page 6
> [![Figure 2 of the FlashAttention paper: more arithmetic, nine times less memory traffic and a runtime of 7.3 instead of 41.7 milliseconds](/img/attention/papers/p1-flash-figure2.png)](/img/attention/papers/p1-flash-figure2.png)
>
> **What it says:** For GPT-2 medium on an A100, forward and backward. FlashAttention does *more* arithmetic, 75.2 against 66.6 GFLOPs. It moves 4.4 GB instead of 40.3 GB, and it takes 7.3 ms instead of 41.7 ms.
>
> **What it means:**
>
> More arithmetic and 5.7 times faster: the time follows the memory traffic. The middle plot shows the same thing. Larger blocks need fewer trips, and the time falls until something else becomes the limit.

### Training: compute it twice

Training goes through the layer a second time, backwards, and it needs the shares again. The usual way keeps the whole table for that moment. FlashAttention keeps only $$m$$ and $$\ell$$ for each row. From them and from $$Q$$ and $$K$$ it makes each block of shares a second time:

$$
a_j = \frac{e^{s_j - m}}{\ell}
$$

For "mat" that is $$e^{1-2}$$ ÷ 1.64 = 0.368 ÷ 1.64 = 0.22, the share from the first page. This is the extra arithmetic in the figure above. [The maths of scaling and gradients](attention-maths-scaling-and-gradients.md) shows what the backward pass does with the shares.

{{SK:a1_recompute|In short: keep two numbers for each row instead of a whole row of shares, and compute the shares again when training needs them.}}

### Measured on a laptop

The test uses 8 heads of 64 numbers, a causal mask and 32-bit numbers, on the processor of an Apple M5 Pro. The queries, keys and values are ready before the clock starts. I compared the written-out equation with PyTorch's `scaled_dot_product_attention`. In this test that function called its CPU version of FlashAttention. Each time is the median of 5 runs. The memory is how far the peak of the program grew during them.

| Tokens | Written out | PyTorch | Memory, written out | Memory, PyTorch |
|---|---|---|---|---|
| 1,024 | 7.1 ms | 1.9 ms | 67 MiB | 6 MiB |
| 2,048 | 25.8 ms | 5.6 ms | 265 MiB | 9 MiB |
| 4,096 | 107 ms | 18.4 ms | 1,065 MiB | 12 MiB |
| 8,192 | 332 ms | 73.3 ms | 4,241 MiB | 21 MiB |

The large number is easy to check. One table has 8 × 8,192² × 4 bytes = 2 GiB, and the written-out version holds the scores and the shares. Each doubling of the text takes about four times the memory. In blocks the memory grows slowly, but the *time* still grows about four times at the end. The work is still there.

{{FIG:p1_flash|The same test with the backward pass of training. At 8,192 tokens the written-out version needs 6,375 MiB and PyTorch 142 MiB. The times are 1,022 ms and 243 ms.}}

On the GPU of the same chip, 8,192 tokens took 167 ms written out and 25 ms with the PyTorch function. Not all of this gain comes from the blocks. One fused program also avoids many small steps, and the CPU version skips blocks that lie fully in the future. In your own code, call the library function. It does not return the shares, so write the equation out only when you want to look at them.

### Versions 2, 3 and 4

The idea stayed the same. Each version fits it to newer hardware.

| Version | What changed | Reported result |
|---|---|---|
| FlashAttention, 2022 | blocks, a running softmax, shares computed twice | the attention step of GPT-2 up to 7.6 times faster than in PyTorch, the whole training up to 3 times faster than with Hugging Face |
| FlashAttention-2, 2023 | less work that is not matrix multiplication, and many workers on one long text | about 2 times faster than version 1, up to 73% of the peak of an A100 |
| FlashAttention-3, 2024 | moves data and multiplies at the same time, 8-bit numbers | 1.5 to 2 times faster than version 2, 75% of the peak of an H100 with 16-bit numbers |
| FlashAttention-4, 2026 | a faster way to compute $$e^x$$, larger blocks, rescaling only when it is needed | up to 1.3 times faster than NVIDIA's cuDNN 9.13, 71% of the peak of a B200 |

Version 4 has an unexpected reason. The newest GPUs multiply matrices twice as fast as the generation before, but other parts of the chip did not keep up. So the powers $$e^x$$ inside softmax became a bottleneck. The authors give 10% to 25% of these powers to the multiplication units, which compute them with a polynomial. The special unit for $$e^x$$ does the rest.

## Summary

- The work for a whole text grows with the square of its length: $$2 n^2 d_{\text{model}} + 4 n d_{\text{model}}^2$$ multiplications in a layer.
- The stored keys and values grow with the length: 512 KiB per token for Llama 2 7B.
- **FlashAttention** computes the same answer in blocks. It keeps the largest score, a sum and a mix for each row, and never stores the table.
- It saves memory traffic, $$N^2 d^2 / M$$ instead of $$Nd + N^2$$, and not work. At 8,192 tokens on a laptop it took 21 MiB instead of 4,241.

**Next:** [Where attention came from](attention-where-it-came-from.md) goes back to 2014, when this was a small helper for translation.

## References

1. A. Vaswani et al. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
2. T. Dao et al. [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*](https://arxiv.org/abs/2205.14135). NeurIPS 2022.
3. T. Dao. [*FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*](https://arxiv.org/abs/2307.08691). 2023.
4. J. Shah et al. [*FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*](https://arxiv.org/abs/2407.08608). 2024.
5. T. Zadouri et al. [*FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling*](https://arxiv.org/abs/2603.05451). 2026.
6. PyTorch. [`scaled_dot_product_attention`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).
7. The measurements: [`part1_flash.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part1_flash.py), with PyTorch 2.14.1.

<!--PAGE
slug: attention-where-it-came-from
title: "Where Attention Came From: 2014 to the Transformer"
description: "How a small helper for translation became the whole model in three years, and how one text can ask questions about another."
-->

"The cat sat on the mat because it was tired." Put this into German, and "it" must become "sie", because the German word for cat is feminine. I gave the sentence to a small translation model. In the layer with the clearest pattern, it gave **63% of its attention to "it"** when it wrote "sie", and 70% to "tired" when it wrote "müde".

For this job, attention came into translation in 2014. Three years later it was no longer a helper, but the centre of the model. This page tells that story with its equations. It builds on [score, share and mix](attention-1-self-attention.md).

> [!TIP] The whole idea in one minute
> Old translation models squeezed a sentence into one list of numbers. In 2014, attention let the writer look back at every word. In 2015 a plain dot product replaced the small network that gave the scores. In 2016 some models let a text look at itself. In 2017 the Transformer removed the word-by-word reader and let attention do its work. When one text looks at another, that is still called cross-attention, and speech and image models use it today.

{{SK:a1_timeline|In short: each step took something away, first the small network for the scores, then the reader that went word by word.}}

## Where the idea came from

The translation models of 2014 were pairs. An *encoder* read the sentence word by word and kept one running summary of fixed size. A *decoder* wrote the translation from the final summary. (Such a word-by-word reader is a *recurrent neural network*, or RNN.)

The paper that brought attention to translation names the problem in its first section.

> [!PAPER] Bahdanau, Cho, Bengio (2014) · Section 1, Introduction · page 1
> [![The introduction of the Bahdanau paper, with the sentence about compressing a whole sentence into a fixed-length vector highlighted](/img/attention/papers/bahdanau-bottleneck.png)](/img/attention/papers/bahdanau-bottleneck.png)
>
> **What it says:** All the information of the source sentence must be squeezed into one fixed-length vector. Long sentences do not fit, and translation quality "deteriorates rapidly" as sentences get longer.
>
> **What it means:**
>
> A summary of fixed size is like one sheet of paper for a whole book. The authors propose not to summarise at all. Keep a note on every word, and let the writer look at the notes it needs.
>
> Every later idea in this series works on the same question. How can a model use a lot of text without one small bottleneck?

So they kept one vector $$h_j$$ for each English word $$j$$. Now fix the next French word, number $$i$$. Give every English word a match score $$e_{ij}$$. Turn the scores into shares $$\alpha_{ij}$$. Add up the vectors by share, and call the result $$c_i$$:

<!--EQ: Additive attention of 2014 | Scores a match with a small network, then shares and mixes as today.-->
$$
\begin{aligned}
e_{ij} &= v_a^\top \tanh(W_a s_{i-1} + U_a h_j) \\[4pt]
\alpha_{ij} &= \frac{\exp(e_{ij})}{\sum_{k=1}^{T_x} \exp(e_{ik})} \\[4pt]
c_i &= \sum_{j=1}^{T_x} \alpha_{ij}\, h_j
\end{aligned}
$$

These are score, share and mix. The first equation is a small network, the *alignment model*. In it, $$s_{i-1}$$ is the state of the decoder before it writes word $$i$$, and $$v_a$$, $$W_a$$ and $$U_a$$ are learned. The function tanh squeezes every number to between −1 and 1. The second is softmax over the $$T_x$$ English words, where $$\exp(x)$$ means $$e^x$$ and $$k$$ visits every English word. The third is the weighted sum, called the *context vector* $$c_i$$.

Try it by hand with two source words and the vectors [1, 0] and [0, 1]. Let the decoder state be 0, let $$U_a$$ pick the first number of a vector, and let $$v_a$$ be 1. The scores are tanh(1) = 0.76 and tanh(0) = 0. The shares are 2.14 ÷ 3.14 = 0.68 and 0.32. So the context vector is 0.68 × [1, 0] + 0.32 × [0, 1] = [0.68, 0.32]. The decoder then computes its next state from three things: $$s_i = f(s_{i-1}, y_{i-1}, c_i)$$, where $$y_{i-1}$$ is the word it has just written and $$f$$ is the recurrent network.

Score, share and mix are still the core today. Two things changed. A dot product replaced the small network. And the question no longer has to come from a decoder that looks at another text: the words of one text can ask each other.

The authors also drew the weights as pictures, and these showed something that nobody had programmed.

> [!PAPER] Bahdanau et al. (2014) · Section 5.2.1, Alignment · page 6, Figure 3
> [![Figure 3 of the Bahdanau paper: four attention matrices between English source words and French output words](/img/attention/papers/bahdanau-alignments.png)](/img/attention/papers/bahdanau-alignments.png)
>
> **What it says:** Each square is one translation, with English words as columns and French words as rows. The bright cells mostly follow the diagonal. But in panel (a), "European Economic Area" became "zone économique européenne", in reverse order, and the bright cells turn around to follow it.
>
> **What it means:**
>
> The model learned which word belongs to which from example translations alone. That was an old and hard problem in translation. It was also early evidence that attention weights can be read, and that they often mean something.

## 2015: simpler scores, and a window

Luong et al. (2015) asked which score is really needed. They call the state of the writer $$h_t$$ and the vector of source word $$s$$ $$\bar{h}_s$$, and they compared three:

<!--EQ: Three ways to score a match | Compares the dot product, one learned matrix, and a small network.-->
$$
\operatorname{score}(h_t, \bar{h}_s) =
\begin{cases}
h_t^\top \bar{h}_s & \text{dot} \\
h_t^\top W_a \bar{h}_s & \text{general} \\
v_a^\top \tanh(W_a [h_t; \bar{h}_s]) & \text{concat}
\end{cases}
$$

*Dot* multiplies and adds. *General* puts a learned matrix $$W_a$$ in between, so the two vectors do not have to speak the same language. *Concat* writes the two vectors one after the other, $$[h_t; \bar{h}_s]$$, and sends them through a small network with the learned $$W_a$$ and $$v_a$$.

By hand, take $$h_t$$ = [1, 2] and two source words, [1, 0] and [0, 1].

- **Dot:** the scores are 1 and 2. Softmax gives 0.27 and 0.73.
- **General**, with a $$W_a$$ that doubles the first number and halves the second: the scores are 2 and 1. The shares turn around, 0.73 and 0.27.
- **Concat**, with a $$W_a$$ that adds the two vectors and $$v_a$$ = [1, 1]: the sums are [2, 2] and [1, 3]. The scores are 2 × tanh(2) = 1.93 and tanh(1) + tanh(3) = 1.76. The shares are 0.54 and 0.46.

{{SK:a1_scores|In short: three ways to compare two vectors, from the simplest to the one of 2014.}}

Today's attention is *general* in two halves. The score is $$(x W_q)(y W_k)^\top = x\, W_q W_k^\top\, y^\top$$, where $$x$$ is the vector of the word that asks and $$y$$ that of the word that answers. So $$W_q W_k^\top$$ plays the part of $$W_a$$. Cutting it in two also makes it smaller: for vectors of 512 and heads of 64, two matrices of 512 × 64 hold 65,536 weights, and one of 512 × 512 holds 262,144.

> [!PAPER] Luong, Pham, Manning (2015), Effective Approaches to Attention-based Neural Machine Translation · Section 3.1 · page 3
> [![The three score functions of Luong et al.: dot, general and concat](/img/attention/papers/p1-luong-scores.png)](/img/attention/papers/p1-luong-scores.png)
>
> **What it says:** The score is a "content-based function", with the three alternatives dot, general and concat.
>
> **What it means:**
>
> In their tests, *dot* worked well for attention over the whole sentence, and *general* was better with a window. *Concat* did not do well, and the authors say that this needs more analysis. The transformer paper later gave the practical reason for the dot product: it is much faster, because it is one matrix multiplication.

### Global and local attention

Looking at every source word is expensive for a long text. So the same paper also tried a window. The model first guesses a place $$p_t$$ in the source sentence, and then looks only at the words up to $$D$$ places away:

<!--EQ: Local attention of 2015 | Predicts where to look, and gives words near that place more weight.-->
$$
\begin{aligned}
p_t &= S \cdot \operatorname{sigmoid}\!\left(v_p^\top \tanh(W_p h_t)\right) \\
\alpha_t(s) &= \operatorname{align}(h_t, \bar{h}_s)\; \exp\!\left(-\frac{(s - p_t)^2}{2\sigma^2}\right) \\
\sigma &= \frac{D}{2}
\end{aligned}
$$

$$S$$ is the length of the source sentence, and $$v_p$$ and $$W_p$$ are learned. Sigmoid gives a number between 0 and 1, so $$p_t$$ always lies inside the sentence. *Align* is the usual softmax share inside the window. The last factor is a bell curve: 1 at the guessed place, and smaller further away.

By hand, take 10 source words, a sigmoid of 0.42 and $$D = 2$$. Then $$p_t$$ = 4.2 and $$\sigma$$ = 1. The window holds the words 3, 4, 5 and 6, and the bell gives 0.49, 0.98, 0.73 and 0.20. With equal shares of 0.25, the weights are 0.12, 0.25, 0.18 and 0.05. They no longer add up to 1, and the paper leaves them so. (The paper fixes the window at $$2D + 1$$ places, so a real program first rounds $$p_t$$.)

{{SK:a1_window|In short: guess a place, look only near it, and trust the middle of the window most.}}

The window worked. On English to German it gave the best single model of the paper, with 19.0 BLEU. The best model that looks at the whole sentence had 18.6. (BLEU scores a translation from 0 to 100.) The idea is back today for another reason, and [sliding-window attention](attention-3-sliding-window-sparse.md) is about that.

## 2016 and 2017: a text looks at itself

Until here, one text asks and another answers. In 2016, Cheng et al. let a reader look back at the words of the *same* sentence. Parikh et al. showed that a model built mostly from attention, without a word-by-word reader, can compare two sentences well. In March 2017, Lin et al. used the word **self-attention** for a layer that turns a sentence into a few vectors.

These were still parts of other models, or models for one small task. In June 2017, *Attention Is All You Need* removed the word-by-word reader and made attention the main way in which words share information. That design is the **transformer**. When the words of one text look at each other, that is self-attention. When a text looks at another text, as in translation, it is **cross-attention**.

| Year | What happened | Role of attention |
|---|---|---|
| 2014 | Bahdanau et al.: attention for translation | a helper for a word-by-word reader |
| 2017 | Vaswani et al.: the transformer | replaces that reader completely |
| 2018 | BERT and GPT | transformers trained first on large amounts of text |
| 2020 | Vision Transformer | images cut into patches and treated as tokens |
| 2021 to 2022 | AlphaFold 2, Whisper | protein structures and speech |
| 2022 onward | today's chatbots, and open models such as Llama, Qwen, Gemma and DeepSeek | large language models built on attention layers |

The same kinds of heads work inside these products. A translator aligns words across languages. A search model matches the meaning of a question and a document. A code assistant links a variable to the line that defined it.

## Cross-attention: one text asks another

The transformer kept the old job too. Its decoder has one more attention layer in each block, and only one thing changes there: the questions come from one text, and the labels and contents from another.

<!--EQ: Cross-attention | Lets the words of one text collect information from another text.-->
$$
\begin{gathered}
Q = Y W_q, \quad K = X W_k, \quad V = X W_v \\
\underbrace{\operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right)}_{m \times n} \; \underbrace{V}_{n \times d_v}
\end{gathered}
$$

$$Y$$ holds the vectors of the $$m$$ places that are being written, and $$X$$ the vectors of the $$n$$ words that were read. So the table has $$m$$ rows and $$n$$ columns. It does not have to be square. The result has $$m$$ rows, one answer for each word that asks.

**A tiny example.** Two places in the German text ask. The place where "Katze" will stand has the query [2, 0], and the place for "müde" has [0, 2]. Three English words answer:

| Word | Key | Value |
|---|---|---|
| The | [0, 0] | [1, 1] |
| cat | [1, 0] | [6, 0] |
| tired | [0, 1] | [0, 6] |

"Katze" scores 0, 2 and 0. Divided by $$\sqrt{2}$$ that is 0, 1.41 and 0, and softmax gives 0.16, 0.67 and 0.16. Its answer is 0.16 × [1, 1] + 0.67 × [6, 0] + 0.16 × [0, 6] = [4.2, 1.1]. "Müde" gets the mirror image, [1.1, 4.2].

{{SK:a1_cross|In short: German words ask, English words answer. The table is 2 by 3, and no mask is needed, because the English sentence is complete.}}

Two practical points follow. There is no causal mask, because the other text is already finished. And its keys and values never change, so the model computes them once and uses them for every word it writes.

Here is the real thing. The model is a small English to German transformer, opus-mt-en-de, with 6 decoder layers of 8 heads. It wrote "Die Katze saß auf der Matte, weil sie müde war."

{{FIG:p1_align|Cross-attention in the fifth of six decoder layers, the one with the clearest pattern, as the average of its 8 heads. Each row shows where the model looked when it produced that German token. The last column is the end mark of the English sentence, a place to rest.}}

"Katze" gives 85% to "cat", "Matt" gives 87% to "mat", "weil" gives 64% to "because", and "sie" gives 63% to "it". The pair "müde war" stands in the other order than "was tired". The attention of "müde" still goes to "tired", just as in the picture of 2014. In the first layers there is no such clear pattern.

{{SCENE:attn_bridge|The German text is written word by word, and each word reaches back over the gap to the English words. The towers are the shares from the map above. Pick "sie" or "müde" to see one look slowly.}}

Be careful with "sie". It fits the cat, but the German word for the mat is feminine too. So this sentence does not prove that the model knew who was tired.

### Where cross-attention lives today

Most text models that chat have no cross-attention. They put the question and the answer into one text and use self-attention for everything. But when the two sides are different kinds of data, it is still common:

- **Speech.** Whisper reads 30 seconds of sound and keeps 1,500 vectors for it. The decoder writes the words and looks at the sound through cross-attention in every block.
- **Images from words.** In latent diffusion, the method behind Stable Diffusion, the places of the picture ask, and the words of the prompt answer.
- **Pictures in a language model.** The Llama 3 report adds images through new cross-attention layers, one after every fourth self-attention layer. The language model itself stays as it was.

> [!PAPER] Rombach et al. (2021), High-Resolution Image Synthesis with Latent Diffusion Models · Section 3.3 · page 4
> [![Section 3.3 of the latent diffusion paper: queries come from the image, keys and values from the encoded prompt](/img/attention/papers/p1-ldm-cross.png)](/img/attention/papers/p1-ldm-cross.png)
>
> **What it says:** The image network gets a cross-attention layer. $$Q$$ comes from $$\varphi_i(z_t)$$, the picture in progress, and $$K$$ and $$V$$ come from $$\tau_\theta(y)$$, the encoded prompt.
>
> **What it means:**
>
> It is the equation of this page with another pair of texts. Each place in the picture asks "which words of the prompt are about me?". Translation was only the first use of a general tool: let one set of things ask another.

<details>
<summary>Four more passages: the 2014 weights, the 2017 diagram, and the results that made it famous</summary>

> [!PAPER] Bahdanau et al. (2014) · Section 3.1, Decoder · page 3, Equation (6)
> [![Equation 6 of the Bahdanau paper, the softmax that turns alignment scores into attention weights, highlighted](/img/attention/papers/bahdanau-weights.png)](/img/attention/papers/bahdanau-weights.png)
>
> **What it says:** The weight $$\alpha_{ij}$$ is a softmax over alignment scores $$e_{ij}$$, and each score comes from a small network $$a$$ that compares the decoder state with one source word.
>
> **What it means:**
>
> "Score every input, softmax the scores, take the weighted average" is still what every softmax attention layer does. The transformer changed how the score is computed, and where the queries come from.

> [!PAPER] Vaswani et al. (2017) · Section 3.2 · page 4, Figure 2
> [![Figure 2 of Attention Is All You Need: block diagrams of scaled dot-product attention and multi-head attention](/img/attention/papers/vaswani-figure2.png)](/img/attention/papers/vaswani-figure2.png)
>
> **What it says:** Read the left diagram from the bottom up: multiply Q and K (MatMul), Scale by $$1/\sqrt{d_k}$$, Mask (optional), SoftMax, then multiply by V. The right diagram runs several of these in parallel.
>
> **What it means:**
>
> The left side is score, shrink, hide the future, share, mix. If you can read this figure, you can read the attention part of almost any model's code.

> [!PAPER] Vaswani et al. (2017) · Abstract · page 1
> [![The abstract of Attention Is All You Need, with the English-to-French result of 41.8 BLEU after 3.5 days of training on eight GPUs highlighted](/img/attention/papers/vaswani-abstract-result.png)](/img/attention/papers/vaswani-abstract-result.png)
>
> **What it says:** A new single-model record of 41.8 BLEU on English-to-French "after training for 3.5 days on eight GPUs, a small fraction of the training costs of the best models from the literature".
>
> **What it means:**
>
> BLEU scores a translation from 0 to 100 by counting the short word sequences that also appear in human translations. The better score got attention noticed. The cheaper training let people build much larger models on much more text.

> [!PAPER] Vaswani et al. (2017) · Section 6.1, Machine Translation · page 8, Table 2
> [![Table 2 of Attention Is All You Need: BLEU scores and training costs of earlier translation systems and the Transformer, with the Transformer (big) row highlighted](/img/attention/papers/vaswani-bleu.png)](/img/attention/papers/vaswani-bleu.png)
>
> **What it says:** The big transformer scores 28.4 (EN-DE) and 41.8 (EN-FR), beating every earlier system including ensembles. Its training cost (last two columns, in FLOPs) is about 3 to 50 times lower than those ensembles, and the smaller base model is cheaper still.
>
> **What it means:**
>
> An ensemble is a group of models that vote. One transformer beat groups of older models on both tests, English to German and English to French, and it was cheaper to train.
>
> The French score is not the same everywhere. The abstract and the table of the arXiv version say 41.8. Its text in Section 6.1, and the paper printed at the conference, say 41.0. Only 41.8 is above the best older ensemble (41.29).

</details>

## Summary

- The attention of 2014 let a translation model look back at every source word. Its scores came from a small network.
- In 2015 came the plain dot product, a score with one matrix, and a window that looks at a few words only.
- In 2017 the transformer removed the word-by-word reader, and attention alone carried information between words. **Self-attention** is one text that looks at itself.
- **Cross-attention** takes the queries from one text and the keys and values from another. Its table has one row for each word that asks and one column for each word that answers.

**Next:** [Position before RoPE](attention-position-before-rope.md) returns to the open problem of [all words at once](attention-all-words-at-once.md#what-attention-cannot-see-the-order): how does a model learn which word came first?

## References

1. D. Bahdanau, K. Cho, Y. Bengio. [*Neural Machine Translation by Jointly Learning to Align and Translate*](https://arxiv.org/abs/1409.0473). 2014.
2. K. Xu et al. [*Show, Attend and Tell: Neural Image Caption Generation with Visual Attention*](https://arxiv.org/abs/1502.03044). ICML 2015.
3. M.-T. Luong, H. Pham, C. Manning. [*Effective Approaches to Attention-based Neural Machine Translation*](https://arxiv.org/abs/1508.04025). EMNLP 2015.
4. J. Cheng, L. Dong, M. Lapata. [*Long Short-Term Memory-Networks for Machine Reading*](https://arxiv.org/abs/1601.06733). EMNLP 2016.
5. A. Parikh et al. [*A Decomposable Attention Model for Natural Language Inference*](https://arxiv.org/abs/1606.01933). EMNLP 2016.
6. Z. Lin et al. [*A Structured Self-Attentive Sentence Embedding*](https://arxiv.org/abs/1703.03130). ICLR 2017.
7. A. Vaswani et al. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
8. R. Rombach et al. [*High-Resolution Image Synthesis with Latent Diffusion Models*](https://arxiv.org/abs/2112.10752). CVPR 2022.
9. A. Radford et al. [*Robust Speech Recognition via Large-Scale Weak Supervision*](https://arxiv.org/abs/2212.04356) (Whisper). 2022. The [configuration of whisper-tiny](https://huggingface.co/openai/whisper-tiny/blob/main/config.json) gives the 1,500 places.
10. Llama Team. [*The Llama 3 Herd of Models*](https://arxiv.org/abs/2407.21783), Section 7. 2024.
11. Helsinki-NLP. [opus-mt-en-de](https://huggingface.co/Helsinki-NLP/opus-mt-en-de). The measurement: [`part1_cross.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part1_cross.py).
