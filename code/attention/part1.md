---
title: "Attention, Part 1: Self-Attention and Multi-Head Attention"
description: "How does a model know what \"it\" refers to? Self-attention from zero: queries, keys and values worked by hand, softmax, the causal mask, why scores are divided by √d, many heads, and what real heads inside Qwen2.5 learn."
date: 2026-10-04
tags: [attention, transformers, llm]
series: "Attention, From the Ground Up"
series_part: 1
motif: graph
accent: "#7c9cff"
---

> The cat sat on the mat because it was tired.

Stop at "it". You have not read "was tired" yet. Which word would you look back at?

A language model looks back too. It gives every word it has read a **share of its attention**, and the shares add up to 1. Then it uses the shares to collect information from those words. Because the words of one text look at each other, this is called **self-attention**. Each separate calculation of this kind is an **attention head**, and a model has many of them.

I gave this sentence to a small model, Qwen2.5-0.5B, and looked inside all of its 336 heads. In one of them, "it" gives **83% of its attention to "cat"**. Nobody programmed this habit. The model learned it from text.

Where does a number like 83% come from? On this page we work one out by hand, with small numbers.

{{SK:a1_map|The path of this page. The first five stops are the whole idea, in order. The last three go deeper: one detail that makes training work, the bill, and the history.}}

> [!TIP] The whole idea in one minute
> Every word becomes a list of numbers. To update a word, the model lets it **ask a question**. The question is compared with a **label** on every word it may see, and the matches become shares that add up to 1. Then the word takes in what the others **contain**, by share. All words do this at the same time. Many small copies, called heads, run side by side, and each can learn to look for something else.

This is Part 1 of four. [Part 2](attention-2-mqa-gqa-mla.md) makes each word store less. [Part 3](attention-3-sliding-window-sparse.md) makes each word look at fewer words. [Part 4](attention-4-linear-hybrid.md) replaces most attention layers with something cheaper.

## First: words become numbers

A model cuts text into **tokens**: whole words, parts of words, and punctuation marks. Our sentence is 11 tokens, with the full stop. Here every word is one token, and the full stop is one more, so I use both names.

Then each token becomes a **vector**, a list of numbers. The model learns these numbers in training. Words that are used in similar ways end up with similar lists.

{{FIG:p1_vectors|Every token becomes a vector (the numbers here are only an illustration). In a real model the list has hundreds or thousands of numbers.}}

At the start, the list for "it" is the same in every sentence. It cannot say *which* thing "it" is. That is the job of attention: to move information from "cat" into "it".

## The problem attention solved

Older translation models read a whole sentence into one list of numbers, and then wrote the translation from that list alone. Five words or fifty, the list had the same size, so long sentences became blurry. Attention keeps a separate note for every word and looks at the notes when it needs them.

{{SK:a1_squeeze|In short: the old model wrote the translation from one small summary. With attention, the writer looks back at every word each time it writes one, and leans on the words that matter now.}}

[Where the idea came from](#where-the-idea-came-from) tells that story, with the equations of 2014. The version that most models use now came in 2017, and it is the one we build next.

## One word asks, the others answer

Think of a library. You arrive with a question. Every book has a title on its back and pages inside. You compare your question with all the titles, and then you read mostly from the books that match best.

Each word plays all three parts. From its vector, the model makes three new ones:

- a **query** (Q), the question: *what am I looking for?*
- a **key** (K), the title: *what am I?*
- a **value** (V), the pages: *what do I hand over if I am chosen?*

{{SK:a1_library|In short: the word "it" brings a query. Every word shows a key, and the query is compared with all of them. The values of the best matches are what "it" takes away.}}

Three learned grids of numbers do this. A grid of numbers is a *matrix*. To multiply a vector by a matrix, you mix its numbers in a fixed way, and you get a new vector:

$$
q = x\,W_q \qquad k = x\,W_k \qquad v = x\,W_v
$$

Here $$x$$ is the vector of one word. $$W_q$$, $$W_k$$ and $$W_v$$ are the three matrices, the same for every word. Training adjusts them, so the model learns which questions are useful to ask.

A small example: take the vector [1, 2] and a matrix with the rows [2, 0] and [0, 1]. The result is 1 × [2, 0] + 2 × [0, 1] = [2, 2]. Each number of the vector says how much of its row to take.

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

$$
q \cdot k = q_1 k_1 + q_2 k_2 + \dots + q_d k_d
$$

Here $$q_1$$ is the first number of the query, $$k_1$$ the first number of the key, and $$d$$ is how many numbers each has. For "it" and "cat": 2 × 1 + 2 × 1 + 0 × 0 + 0 × 0 = **4**. For "mat" only the first number matches, so the score is **2**. For "sat" and for "it" itself it is **0**.

### Shrink: divide by √d

Count the numbers in one key and call that count $$d$$. Our keys have 4 numbers, so $$d = 4$$ and $$\sqrt{d} = 2$$. Divide every score by 2:

$$
s_j = \frac{q \cdot k_j}{\sqrt{d}}
$$

| | cat | sat | mat | it |
|---|---|---|---|---|
| Score | 4 | 0 | 2 | 0 |
| After ÷ 2 | 2 | 0 | 1 | 0 |

"Cat" still wins, but its lead is smaller. Why make the lead smaller? With hundreds of numbers in a key, even a chance match can give a huge score. [Why divide by √d?](#why-divide-by-d) measures this.

### Share: softmax

Scores can be any size, and they can be negative. To mix values we need shares: positive numbers that add up to 1. **Softmax** makes them:

$$
a_j = \frac{e^{s_j}}{e^{s_1} + e^{s_2} + \dots + e^{s_n}}
$$

Here $$s_j$$ is the score of word $$j$$ after the division, and $$n$$ is the number of words. $$e$$ is about 2.718, and $$a_j$$ is the share that word $$j$$ gets. A power of $$e$$ is always positive, and dividing by the total makes the shares add up to 1.

By hand: $$e^2 = 7.39$$, $$e^0 = 1$$, $$e^1 = 2.72$$, $$e^0 = 1$$. The total is 12.11. So "cat" gets 7.39 ÷ 12.11 = **0.61**, "mat" gets **0.22**, and the other two get **0.08** each. (Rounding makes the sum 0.99.) These shares are the **attention weights**.

### Mix: add up the values

The answer to "it" is the sum of all values, each multiplied by its share:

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

Here $$x$$ is the vector of the word before the layer, and $$x'$$ is the vector after it. A separate small example: if $$x$$ is [1, 2] and the answer is [6.1, 2.2], then $$x'$$ is [7.1, 4.2]. So a word keeps what it was and gains what it found. (A real layer first joins the answers of several heads and brings them back to the size of $$x$$. That comes [below](#many-heads-instead-of-one).)

Do not read a share as a prediction. The 0.61 says how much "it" takes from "cat". It does not say how likely any next word is. The new vector goes through more layers, and only at the very end does the model give a probability to every possible next word.

{{SK:a1_steps|In short: score, shrink, share, mix. Four small sums turn "which word do I need?" into one new vector.}}

<details>
<summary>Why multiplying and adding measures a match</summary>

Draw the two vectors as arrows. Two things decide the result: how long the arrows are, and the angle between them.

$$
q \cdot k = \lVert q \rVert \, \lVert k \rVert \cos\theta
$$

Here $$\lVert q \rVert$$ is the length of the arrow $$q$$, and $$\theta$$ is the angle. For [1, 0] and [2, 2] the lengths are 1 and 2.83 and the angle is 45°, so the result is about 2.83 × 0.71 = 2.01. Without rounding it is exactly 2, the same as the sum 1 × 2 + 0 × 2.

{{FIG:p1_dot|For arrows of the same length, the dot product is large when they point the same way, zero at a right angle, and negative when they point in opposite directions.}}

</details>

## All words at once

Every word asks its own question, not only "it". So stack the queries of all words as the rows of one matrix $$Q$$, and do the same for the keys and the values. One matrix multiplication then gives every score. This is why attention is fast on a GPU.

One rule is missing. A language model learns by guessing the **next** word at every place:

| It may see | It must guess |
|---|---|
| The | cat |
| The cat | sat |
| The cat sat | on |

If "cat" could look at "sat", the model would copy the answer and learn nothing. And when it writes, later words do not exist yet. So we hide the future. This rule is the **causal mask**.

{{SK:a1_mask|In short: every word sees itself and the words before it. The six dashed cells are the future.}}

How do you hide a word? Add $$-\infty$$ to its score before softmax. Take the second word of four, and let all its scores be 0:

$$
\begin{aligned}
[0, 0, 0, 0] + [0, 0, -\infty, -\infty] &= [0, 0, -\infty, -\infty] \\
\operatorname{softmax} &= [0.5, 0.5, 0, 0]
\end{aligned}
$$

The two future words get exactly nothing, because $$e^{-\infty} = 0$$. A score of 0 would not hide them. It would still count as $$e^0 = 1$$, and all four words would get 0.25.

Here is everything on one line, the most important equation of this series:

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

The grid describes the *calculation*. A program does not have to store it. [FlashAttention](https://arxiv.org/abs/2205.14135) works through the grid in small blocks and never keeps the whole of it in memory.

### What attention cannot see: the order

Look at the equation again. Nothing in it says *where* a word stands. The mask hides later words, but an earlier word gets the same score from any place. Swap two earlier words, and the same terms are added in another order. Take "the cat sees the dog **and**" and "the dog sees the cat **and**". In the first layer, "and" gets exactly the same answer in both.

That is one layer. In a deep model the mask itself gives a hint, because each place sees a different number of words. Haviv et al. (2022) trained models without any position numbers, and those models still learned a lot about the order.

Most models do not rely on that hint. They put the position into the numbers. The first transformer added a position vector to each word:

$$
x_t = \text{word}_t + p_t
$$

Here $$\text{word}_t$$ is the vector of the word at place $$t$$, and $$p_t$$ is a vector that depends only on the place. For example, [0.8, −1.2] with the position vector [0.1, 0.5] becomes [0.9, −0.7]. The same word at another place becomes another vector.

Most models today rotate the queries and the keys instead, by an angle that grows with the position. That method is RoPE, and [Part 2](attention-2-mqa-gqa-mla.md#why-position-needs-its-own-key) needs it. The position layer of the first transformer has [its own section in the paper series](/papers/transformer/part-2-the-architecture/).

## Many heads instead of one

One set of three matrices asks one kind of question. A word often needs several answers: who am I, which word stood just before me, what is the verb. One softmax gives one weighted average, and an average of several needs is a blur.

So a model runs several attention calculations side by side. Each one is a **head**, with its own three matrices, and each can learn to look for something else.

{{FIG:p1_heads|Multi-head attention. Each head has its own matrices and its own pattern. The results are placed side by side and mixed by one more matrix, called Wo.}}

$$
\text{head}_i = \text{Attention}(X W_q^{(i)},\; X W_k^{(i)},\; X W_v^{(i)})
$$

$$
\text{MultiHead}(X) = \text{Concat}(\text{head}_1, ..., \text{head}_h) W_o
$$

$$X$$ holds the vectors of all words, one per row. $$W_q^{(i)}$$, $$W_k^{(i)}$$ and $$W_v^{(i)}$$ are the matrices of head $$i$$, and $$h$$ is the number of heads. **Concat** places the results side by side, so each word gets one long vector again. $$W_o$$ mixes the heads, so that what one head found can be used together with what another found.

By hand, with two heads that each return one number, 2 and 3: side by side they make [2, 3]. With the rows [1, 1] and [1, −1] in $$W_o$$, the result is 2 × [1, 1] + 3 × [1, −1] = [5, −1]. Both new numbers now hold something from both heads.

$$W_o$$ also brings the result back to the width of $$X$$. So the "add the answer" step for a whole layer is:

$$
X' = X + \text{MultiHead}(X)
$$

A word with the vector [1, 2] and the answer [5, −1] leaves with [6, 1]. (Real layers also normalise the numbers before or after this step.)

Do eight heads cost eight times as much? No, because each head works with shorter vectors:

$$
d_{\text{head}} = \frac{d_{\text{model}}}{h} = \frac{512}{8} = 64
$$

$$d_{\text{model}}$$ is the length of a word's vector. The first transformer used exactly these numbers. Eight heads of 64 multiply about as many numbers as one head of 512.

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

One big matrix for all heads, cut into pieces, is the same as one small matrix for each head. PyTorch has its own attention function and its own multi-head layer. I gave both the same weights, in 64-bit numbers and with the mask, and compared the results:

```text
our MHA vs F.scaled_dot_product_attention: max |diff| = 1.7e-16
our MHA vs torch.nn.MultiheadAttention:     max |diff| = 1.7e-16
```

The largest difference is $$1.7 \times 10^{-16}$$. That is the rounding error of 64-bit numbers.

</details>

## What real attention heads learn

Random matrices show *how* attention works. To see *what* it does, look inside a trained model. Qwen2.5-0.5B has 24 layers with 14 heads each, so **336 heads**. I gave it our sentence and read the weights of all of them. Then I searched for three patterns, and for each pattern I show the head where it is strongest. (Layers and heads are counted from 0.)

One difference from the page above: in each layer of this model, 14 query heads share 2 sets of keys and values. [Part 2](attention-2-mqa-gqa-mla.md) explains why. Each head still has its own pattern of attention.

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
> It looks harmless. But [Part 3](attention-3-sliding-window-sparse.md) shows that a model breaks when you cut off that first token, and [Part 4](attention-4-linear-hybrid.md) shows a fix.

**That is the whole idea.** A word asks, the matches become shares, the shares mix the values, and many heads do it side by side. The next sections go deeper: one detail that makes training work, the cost, and the history.

## Why divide by √d?

The shrink step looks like a small detail. Without it, long vectors make softmax one-sided, and that can make learning harder. In our example, softmax would see the scores 4, 0, 2, 0. The share of "cat" would go from 0.61 to 0.85, and "mat" would drop to 0.12. With longer vectors the effect becomes extreme.

I measured it with 10,000 random queries. Each was scored against 64 random keys, for four vector lengths. The *spread* is the standard deviation: how far a score usually is from the average.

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

So when one word has nearly everything, no score has much effect. The queries and keys then get almost no training signal. (The values still learn, because they do not go through softmax.)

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

## The cost that every other part tries to cut

Attention has two bills, and both grow with the length of the text.

**Work.** There is one score for each pair of words, and each score takes one multiplication for each number in the vectors. For $$n$$ words and $$h$$ heads with $$d_{\text{head}}$$ numbers per key, the scores of one layer need

$$
\text{multiplications} = n^2 \times h \times d_{\text{head}} = n^2 \times d_{\text{model}}
$$

Our four words with vectors of 4 need 4² × 4 = 64. With 1,000 words and 512 numbers per word it is 1,000² × 512 = 512 million, in every layer. With 2,000 words it is 2,048 million. (The mask hides about half of the pairs, but the growth stays the same.)

The attention layer does more than score. Mixing the values takes $$n^2 \times h \times d_v$$ multiplications, where $$d_v$$ is the count of numbers in one value. In our worked example that is 4² × 1 × 2 = 32. In most models values are as long as keys, so mixing costs the same $$n^2 \times d_{\text{model}}$$ again. The four matrices $$W_q$$, $$W_k$$, $$W_v$$ and $$W_o$$ cost $$d_{\text{model}}^2$$ each for every word:

$$
\text{attention layer} \approx 2\, n^2\, d_{\text{model}} + 4\, n\, d_{\text{model}}^2
$$

With 1,000 words and 512 numbers, that is 1,024 million + 1,049 million. With 2,000 words it is 4,096 million + 2,097 million, about 3 times as much in total. The first part grows with the square, so it takes over as the text gets longer.

{{SK:a1_cost|In short: attention fills a grid with a cell for every pair of words. Double the text and the grid has four times as many cells.}}

**Memory.** A model reads your question in one go, all rows of the grid together. Then it writes the reply one word at a time, and each new word needs only one new row. With 1,000 words before it, that is about 1,000 scores per head.

That row needs the keys and values of all earlier words. The model keeps them, so it does not have to compute them again. This store is the **KV cache**, and each word adds

$$
\text{bytes per word} = 2 \times L \times h \times d_{\text{head}} \times b
$$

The 2 counts one key and one value, $$L$$ is the number of layers, and $$b$$ is the bytes per number.

A toy model first, with 1 layer, 2 heads of 4 numbers, and 2 bytes per number. It needs 2 × 1 × 2 × 4 × 2 = **32 bytes** per word.

Now Llama 2 7B, with 32 layers, 32 heads of 128 numbers, and 2 bytes per number. It needs 2 × 32 × 32 × 128 × 2 = **524,288 bytes** per token.

| Llama 2 7B has read | KV cache |
|---|---|
| 1 token | 512 KiB |
| 1,024 tokens | 512 MiB |
| 4,096 tokens, its limit | **2 GiB** |

[LLM Inference, Part 2](llm-inference-2-kv-cache.md) follows those bytes on a real GPU.

Here every head has its own keys and values. In many newer models, Qwen2.5 among them, heads share them. Then $$h$$ counts only the key/value heads. That is the subject of Part 2.

> [!PAPER] Vaswani et al. (2017) · Section 4, Why Self-Attention · page 6, Table 1
> [![Table 1 of Attention Is All You Need comparing self-attention, recurrent and convolutional layers, with the self-attention row highlighted](/img/attention/papers/vaswani-table1.png)](/img/attention/papers/vaswani-table1.png)
>
> **What it says:** Self-attention costs $$O(n^2 \cdot d)$$ per layer, but needs only $$O(1)$$ sequential steps, and any two tokens are connected in $$O(1)$$ steps. A recurrent layer costs $$O(n \cdot d^2)$$ but needs $$n$$ steps one after another. In it, information between distant tokens must pass through $$O(n)$$ steps.
>
> **What it means:**
>
> $$O(\cdot)$$ says how a cost grows and leaves out fixed factors. $$O(n^2)$$ is our four-times rule, and $$O(1)$$ means that the length does not matter.
>
> The table is the whole trade. No steps one after another means that training runs in parallel, and that is why transformers won. The price is $$n^2$$. It was small for sentences, and it became large when texts grew to 100,000 tokens.

Each of the next parts cuts one of the two bills:

| Part | Idea | What it cuts |
|---|---|---|
| [2](attention-2-mqa-gqa-mla.md) | MQA, GQA, MLA | **memory**: each token stores fewer or smaller keys and values |
| [3](attention-3-sliding-window-sparse.md) | sliding-window and sparse attention | **work**, and often memory: each token looks at fewer tokens |
| [4](attention-4-linear-hybrid.md) | linear attention, Gated DeltaNet, hybrids | **both**: most layers stop keeping a memory that grows |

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

$$
\begin{aligned}
e_{ij} &= v_a^\top \tanh(W_a s_{i-1} + U_a h_j) \\[4pt]
\alpha_{ij} &= \frac{\exp(e_{ij})}{\sum_{k=1}^{T_x} \exp(e_{ik})} \\[4pt]
c_i &= \sum_{j=1}^{T_x} \alpha_{ij}\, h_j
\end{aligned}
$$

These are score, share and mix. The first equation is a small network, the *alignment model*. In it, $$s_{i-1}$$ is the state of the decoder before it writes word $$i$$, and $$v_a$$, $$W_a$$ and $$U_a$$ are learned. The function tanh squeezes every number to between −1 and 1. The second is softmax over the $$T_x$$ English words, where $$\exp(x)$$ means $$e^x$$ and $$k$$ visits every English word. The third is the weighted sum, called the *context vector* $$c_i$$.

Try it by hand with two source words and the vectors [1, 0] and [0, 1]. Let the decoder state be 0, let $$U_a$$ pick the first number of a vector, and let $$v_a$$ be 1. The scores are tanh(1) = 0.76 and tanh(0) = 0. The shares are 2.14 ÷ 3.14 = 0.68 and 0.32. So the context vector is 0.68 × [1, 0] + 0.32 × [0, 1] = [0.68, 0.32].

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

In 2017, *Attention Is All You Need* removed the word-by-word reader and made attention the main way in which words share information. That design is the **transformer**. When the words of one text look at each other, that is self-attention. When a text looks at another text, as in translation, it is **cross-attention**.

| Year | What happened | Role of attention |
|---|---|---|
| 2014 | Bahdanau et al.: attention for translation | a helper for a word-by-word reader |
| 2017 | Vaswani et al.: the transformer | replaces that reader completely |
| 2018 | BERT and GPT | transformers trained first on large amounts of text |
| 2020 | Vision Transformer | images cut into patches and treated as tokens |
| 2021 to 2022 | AlphaFold 2, Whisper | protein structures and speech |
| 2022 onward | today's chatbots, and open models such as Llama, Qwen, Gemma and DeepSeek | large language models built on attention layers |

The same kinds of heads work inside these products. A translator aligns words across languages. A search model matches the meaning of a question and a document. A code assistant links a variable to the line that defined it.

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

- A model turns every word into a vector. Attention moves information between those vectors.
- Each word makes a **query**, a **key** and a **value**. Score with the dot product, shrink by √d, share with softmax, mix the values.
- For all words at once: $$\operatorname{softmax}(QK^\top/\sqrt{d} + M)\,V$$. The **causal mask** $$M$$ hides the future, and every row of weights adds up to 1.
- The equation has no word order in it. Most models put the position into the numbers.
- **Several heads** run side by side. In Qwen2.5-0.5B, on our sentence, 68% of them rest on the first token. One follows the previous token (84%). One gives 83% of the attention of "it" to "cat".
- Take two random vectors of $$d$$ independent numbers, with mean 0 and variance 1. Their dot product has variance $$d$$. **Dividing by √d** brings the spread back to 1. Without it, one random key took 95% of the attention at $$d = 1{,}024$$.
- The work for a whole text grows with the square of its length. The stored keys and values grow with the length: 512 KiB per token for Llama 2 7B.

<details>
<summary>Run it yourself</summary>

The script that produced the measured numbers is [`code/attention/part1_attention.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part1_attention.py). The six-sentence test is [`part1_coref_check.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/attention/part1_coref_check.py). They need Python with `torch` and `transformers`, and they download Qwen2.5-0.5B (about 1 GB) the first time.

```bash
pip install torch "transformers>=4.56"
python part1_attention.py      # writes results/part1.json
python part1_coref_check.py    # the six pronoun sentences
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

**Next:** [Part 2](attention-2-mqa-gqa-mla.md) starts from those 512 KiB per token and shows how today's models store far less.

## References

1. D. Bahdanau, K. Cho, Y. Bengio. [*Neural Machine Translation by Jointly Learning to Align and Translate*](https://arxiv.org/abs/1409.0473). 2014.
2. A. Vaswani et al. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
3. G. Xiao et al. [*Efficient Streaming Language Models with Attention Sinks*](https://arxiv.org/abs/2309.17453). ICLR 2024.
4. K. Clark, U. Khandelwal, O. Levy, C. Manning. [*What Does BERT Look At? An Analysis of BERT's Attention*](https://arxiv.org/abs/1906.04341). 2019.
5. Qwen Team. [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B).
6. T. Dao et al. [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*](https://arxiv.org/abs/2205.14135). NeurIPS 2022.
7. A. Haviv et al. [*Transformer Language Models without Positional Encodings Still Learn Positional Information*](https://arxiv.org/abs/2203.16634). 2022.
