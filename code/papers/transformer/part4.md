---
title: "Why Self-Attention? The Work"
description: "Three kinds of layers and three questions. We read Table 1 of the paper, derive the cost of each layer and check it against the counter of PyTorch."
part: 4
covers: "§4, Table 1 (column 1)"
date: 2026-10-18
tags: [transformer, attention, complexity, rnn, deep-learning]
---

You can cross a city on foot, by bus or by train. Which one is best depends on what you ask: how much does it cost, how long do you wait, how many changes are there?

Section 4 of the paper asks the same of three kinds of layers. A recurrent layer reads one word after the other. A convolutional layer looks at a small window of neighbours. A self-attention layer lets every word look at every other word. Why choose [attention](part-3-attention.md)? This page sets up the comparison and answers the first question, the cost.

## Three measures for a layer {§4}

> [!PAPER] · §4
> [![The first paragraph of Section 4, with recurrent and convolutional layers, one variable-length sequence of symbol representations and three desiderata highlighted](/img/papers/transformer/p4-intro.png)](/img/papers/transformer/p4-intro.png)
>
> **What it says:** the section compares "self-attention layers to the recurrent and convolutional layers commonly used for mapping one variable-length sequence of symbol representations $$(x_1, ..., x_n)$$ to another sequence of equal length $$(z_1, ..., z_n)$$". To motivate self-attention, the authors "consider three desiderata".
>
> **What it means:**
>
> Think of one layer as a machine on a conveyor belt. A row of $$n$$ vectors comes in, one vector for each word. A row of $$n$$ new vectors goes out, again one for each word. Each vector has $$d$$ numbers. In the base Transformer, $$d = 512$$. All three kinds of layer do this same job, so we can compare them fairly.
>
> The three candidates are three common ways to let words share information. A recurrent layer reads the words one by one and carries a memory. A convolutional layer looks at a small window of neighbours. A self-attention layer lets every word look at every other word at once.
>
> "Desiderata" is Latin for "things we want". The paper wants a layer that is cheap, that a computer can run in parallel, and that lets distant words affect each other easily. The rest of the section scores each layer on these three wishes.

> [!DEFINITION] Representation dimension $$d$$
> The number of values in the vector that stands for one word inside a layer. The base Transformer uses $$d = 512$$, so each word is a list of 512 decimal numbers. The paper also writes $$d_{\text{model}}$$ for it.

> [!DEFINITION] Sequence length $$n$$
> The number of tokens in the input. A token is one word or one piece of a word. The sentence "The cat sat on the mat." is 8 tokens for the tokenizer of the translation model that we use on this page.

> [!PAPER] · §4
> [![The first sentence of Section 4, with another sequence of equal length (z1, ..., zn), xi and zi in R to the d, and hidden layer in a typical sequence transduction encoder or decoder highlighted](/img/papers/transformer/p4-shapes.png)](/img/papers/transformer/p4-shapes.png)
>
> **What it says:** each layer maps $$(x_1, ..., x_n)$$ to "another sequence of equal length $$(z_1, ..., z_n)$$", with $$x_i, z_i \in \mathbb{R}^d$$, "such as a hidden layer in a typical sequence transduction encoder or decoder".
>
> **What it means:**
>
> $$x_i \in \mathbb{R}^d$$ says that each input is a list of $$d$$ real numbers. The same is true of each output. So in code, all three layers take a tensor of shape $$(n, d)$$ and give back a tensor of shape $$(n, d)$$. You could take one layer out of a network and put another kind in its place, and the layers around it would not notice.
>
> This is what makes the comparison fair. The layers differ only in how the $$n$$ positions share information inside. "A hidden layer in a typical ... encoder or decoder" says where such a layer lives: in the middle of a stack, like [one block of the Transformer](part-2-the-architecture.md). The paper compares one layer of each kind here, not whole models.

> [!PAPER] · §4
> [![The paragraphs of Section 4 that name the three measures: total computational complexity per layer, minimum number of sequential operations required, and the path length between long-range dependencies](/img/papers/transformer/p4-desiderata.png)](/img/papers/transformer/p4-desiderata.png)
>
> **What it says:** the three measures are "the total computational complexity per layer", the amount of parallel work "as measured by the minimum number of sequential operations required", and "the path length between long-range dependencies in the network". The authors add: "The shorter these paths ... the easier it is to learn long-range dependencies."
>
> **What it means:**
>
> The first measure is plain cost: how many multiplications one layer needs. The second is about waiting. Some steps must wait for the result of an earlier step, and no number of processors can make them go faster. A GPU has thousands of small cores, so a layer with few waiting steps uses the hardware well.
>
> The third measure is the most subtle. Take the sentence "The keys that the man left on the table are lost". The verb "are" must agree with "keys", eight words back. To learn this, the training signal must travel from "are" back to "keys" through the network. Each hop on the way can weaken the signal or add noise. A short path means a strong, clean signal.
>
> The last sentence cites earlier work on recurrent networks (reference [12]). It showed that gradients in long chains tend to vanish. We [test this claim ourselves](tr-waiting-steps-and-paths.md#the-path-between-two-words).

> [!DEFINITION] Sequential operation
> A step that cannot start before an earlier step ends. A recurrent network must compute the memory of word 1 before word 2, and word 2 before word 3. Such steps form a chain. The length of the chain sets a floor on the time, however many processors you have.

> [!DEFINITION] Path length
> The number of layers or steps that a signal crosses to go from one input position to one output position. For each pair, we take the shortest route. The paper then uses the longest of these routes over all pairs, the **maximum path length**.

{{FIG:sk4_ask|In short: Section 4 asks the same three questions about each kind of layer. A smaller answer is better each time.}}

## Table 1, cell by cell {§Table 1}

> [!PAPER] · Table 1
> [![Table 1 of the paper: maximum path lengths, per-layer complexity and minimum number of sequential operations for self-attention, recurrent, convolutional and restricted self-attention layers](/img/papers/transformer/p4-table1.png)](/img/papers/transformer/p4-table1.png)
>
> **What it says:** "n is the sequence length, d is the representation dimension, k is the kernel size of convolutions and r the size of the neighborhood in restricted self-attention." Self-attention costs $$O(n^2 \cdot d)$$ with $$O(1)$$ sequential operations and path length $$O(1)$$. A recurrent layer costs $$O(n \cdot d^2)$$ with $$O(n)$$ and $$O(n)$$.
>
> **What it means:**
>
> Read the table as a scorecard with three columns. In the two right columns, self-attention gets the best possible score: a constant. It does not matter if the sentence has 10 words or 1,000. All words are handled in one parallel step, and any word reaches any other word in one hop. (In a decoder, a mask hides the later words, so there the rule holds for earlier words only.)
>
> The recurrent layer gets the worst score in both columns: both grow with $$n$$. Its only win is in the first column, and only when sentences are long. The convolutional layer sits in between: no waiting, but a path that still grows with $$n$$.
>
> The last row is a variant that the paper proposes but does not use: attention restricted to $$r$$ neighbours. It trades a longer path for a lower cost, and [it gets its own section](tr-long-texts-and-convolutions.md).

> [!DEFINITION] Big-O notation
> A way to say how a cost grows, without the exact count. $$O(n^2 \cdot d)$$ means "about a fixed number times $$n^2 \cdot d$$". If $$n$$ doubles, the cost becomes about four times larger. $$O(1)$$ means the cost does not grow with $$n$$ at all.

### The first column: work per layer

Where do the two formulas come from? Count the multiplications.

A recurrent layer updates its memory once for each word. Each update multiplies a vector of $$d$$ numbers by a $$d \times d$$ matrix, which is $$d^2$$ multiplications. With $$n$$ words, that is $$n \cdot d^2$$.

In self-attention, each word has a **query** (what it looks for), a **key** (what it offers) and a **value** (what it hands over). Each query is compared with each key. That is $$n \times n$$ pairs. Each comparison is a dot product of two vectors of $$d$$ numbers, so it costs $$d$$ multiplications.

The mix of the values costs the same again: each of the $$n \times d$$ output numbers combines $$n$$ values. So the core of attention costs $$2 n^2 d$$. Table 1 drops the constant 2 and writes $$n^2 \cdot d$$.

$$
\text{self-attention: } n^2 \cdot d \qquad \text{recurrent: } n \cdot d^2 \qquad \frac{n^2 \cdot d}{n \cdot d^2} = \frac{n}{d}
$$

Read the ratio on the right. The two costs share a factor $$n \cdot d$$, so it cancels. What is left is $$n / d$$: sentence length over vector size. When $$n$$ is smaller than $$d$$, attention does less work. When $$n$$ is larger, the recurrent layer does less.

A tiny example you can check by hand. Take $$n = 4$$ words and vectors of $$d = 3$$ numbers. The attention scores are a $$4 \times 4$$ grid of 16 dot products, each with 3 multiplications: 48 in all. The recurrent layer does 4 updates of $$3 \times 3 = 9$$ multiplications: 36 in all. The ratio is $$48 / 36 = 4 / 3$$, which is exactly $$n / d$$. The mix needs another $$4 \times 3 \times 4 = 48$$, so the whole core needs 96.

Now the real sizes, with $$d = 512$$ as in the base model. Our script `tx_part4.py` prints the counts:

| $$n$$ | self-attention $$n^2 d$$ | recurrent $$n d^2$$ | convolution $$k n d^2$$, $$k=3$$ | restricted $$r n d$$, $$r=16$$ | ratio $$n/d$$ |
|---:|---:|---:|---:|---:|---:|
| 10 | 51,200 | 2,621,440 | 7,864,320 | 81,920 | 0.020 |
| 27 | 373,248 | 7,077,888 | 21,233,664 | 221,184 | 0.053 |
| 100 | 5,120,000 | 26,214,400 | 78,643,200 | 819,200 | 0.195 |
| 512 | 134,217,728 | 134,217,728 | 402,653,184 | 4,194,304 | 1.000 |
| 2,048 | 2,147,483,648 | 536,870,912 | 1,610,612,736 | 16,777,216 | 4.000 |
| 8,192 | 34,359,738,368 | 2,147,483,648 | 6,442,450,944 | 67,108,864 | 16.000 |

With these terms, attention needs about 19 times less work than a recurrent layer for 27 tokens. The two meet at $$n = 512 = d$$. At 8,192 tokens, attention needs 16 times more.

These are the terms of Table 1, without constants. Count the mix too, and the ratio is $$2n/d$$. Then attention needs 9.5 times less work at 27 tokens, the two meet at 256 tokens, and at 8,192 attention needs 32 times more. The shape of the story stays the same.

{{FIG:sk4_cross|In short: attention is the cheaper layer until the sentence has as many tokens as the vector has numbers.}}

One honest note. Table 1 counts only the part that differs between the layers. A real attention layer also multiplies every vector by the matrices $$W^Q$$, $$W^K$$, $$W^V$$ and $$W^O$$ of [multi-head attention](tr-multi-head-attention.md). That adds about $$4 \cdot n \cdot d^2$$, the same size as a recurrent layer. A real recurrent layer, such as an LSTM, also has several matrices.

So the table compares the parts that grow differently. The paper does not say which operations it leaves out. [The count in code](#counting-the-work-in-code) shows how much that matters.

### Counting the work in code

The counts in the table came from formulas. Now we count them from code, in two ways. Method 1 reads the shapes and multiplies, with one comment for each term. Method 2 runs the real layers under `FlopCounterMode`, a tool of PyTorch that watches every matrix product and adds up its cost.

```python
def count_self_attention(n, d):
    """Multiply-adds of one self-attention layer, from the shapes (one head, as in Table 1)."""
    scores = n * n * d          # Q K^T: n x n dot products, d multiply-adds each
    mix = n * n * d             # weights V: n output rows, each a sum of n value vectors of d numbers
    proj = 4 * n * d * d        # x W_Q, x W_K, x W_V and the output W_O: n vectors times a d x d matrix, four times
    return scores + mix, proj

def count_recurrent(n, d):
    """Multiply-adds of one recurrent layer h_t = tanh(x_t W + h_{t-1} U)."""
    chain = n * d * d           # h_{t-1} U: one d x d product per position, one after another
    inp = n * d * d             # x_t W: the input part, also d x d per position
    return chain, inp

def count_conv(n, d, k):
    """Multiply-adds of one convolution with kernel width k, d channels in and out."""
    return k * n * d * d        # each of n outputs mixes k input vectors, each with a d x d matrix

def count_separable(n, d, k):
    """Multiply-adds of a depthwise separable convolution: a per-channel window, then a d x d mix."""
    depthwise = k * n * d       # each channel has its own k numbers: no mixing across channels
    pointwise = n * d * d       # a 1 x 1 convolution mixes the d channels at each position
    return depthwise + pointwise

def flops(fn, *args):
    """FLOPs that PyTorch's own counter sees (it counts 2 FLOPs per multiply-add)."""
    with FlopCounterMode(display=False) as fc:
        fn(*args)
    return fc.get_total_flops()
```

> [!DEFINITION] FLOP and multiply-add
> A **FLOP** is one floating-point operation: one addition or one multiplication of two decimal numbers. A dot product of two vectors of $$d$$ numbers needs $$d$$ multiplications and about $$d$$ additions: about $$2d$$ FLOPs, or $$d$$ **multiply-adds**. PyTorch's counter reports FLOPs, so we divide its result by 2.

> [!DEFINITION] Separable convolution
> A convolution split into two steps. In the depthwise step, each of the $$d$$ channels slides its own window of $$k$$ numbers along the sentence. In the pointwise step, a $$d \times d$$ matrix at each position mixes the channels. The two steps cost $$k \cdot n \cdot d$$ and $$n \cdot d^2$$.

The layers themselves are short functions. `attention_core` is the part of self-attention that Table 1 counts. `recurrent_chain` is the part of a recurrent layer that must wait. The convolutions come from PyTorch.

```python
def attention_core(q, k, v):
    """The part of self-attention that Table 1 counts: the scores and the mix. q, k, v: (n, d)."""
    return torch.softmax(q @ k.T / math.sqrt(q.shape[1]), dim=-1) @ v       # (n, d)

def recurrent_chain(xw, U):
    """The part of a recurrent layer that must wait: h_t = tanh(xw_t + h_(t-1) U), one position after another."""
    h = torch.zeros(xw.shape[1])
    for t in range(xw.shape[0]):        # h_t needs h_(t-1): no way to compute the steps at the same time
        h = torch.tanh(xw[t] + h @ U)
    return h                             # the last memory (d,)

n, d, k = 27, 512, 3                                                       # 27 tokens, the base model's d
x = torch.randn(n, d)                                                      # the input: n vectors of d numbers
Wq, Wk, Wv, Wo, W, U = (torch.randn(d, d) / math.sqrt(d) for _ in range(6))
conv = torch.nn.Conv1d(d, d, k, padding=1, bias=False)                     # contiguous kernel of width 3
depthwise = torch.nn.Conv1d(d, d, k, padding=1, groups=d, bias=False)      # one small window per channel
pointwise = torch.nn.Conv1d(d, d, 1, bias=False)                           # mixes the channels
xc = x.T.unsqueeze(0)                                                      # Conv1d wants (batch, channels d, length n)
```

Then we count each part both ways, with $$n = 27$$ tokens and $$d = 512$$:

```python
core, proj = count_self_attention(n, d)
chain, inp = count_recurrent(n, d)
with torch.no_grad():
    q, kk, v = x @ Wq, x @ Wk, x @ Wv
    rows = [  # (part of the layer, Method 1: our count, Method 2: what PyTorch's counter sees)
        ('self-attention core (QK^T and weights V)', core, flops(attention_core, q, kk, v)),
        ('self-attention projections W_Q W_K W_V W_O', proj, flops(lambda: (x @ Wq, x @ Wk, x @ Wv, x @ Wo))),
        ('recurrent chain h U (n steps)', chain, flops(recurrent_chain, x @ W, U)),
        ('recurrent input x W', inp, flops(lambda: x @ W)),
        ('convolution, k = 3', count_conv(n, d, k), flops(conv, xc)),
        ('separable convolution, k = 3', count_separable(n, d, k), flops(lambda: pointwise(depthwise(xc)))),
    ]
```

```text
part of the layer                               our count  counter / 2  equal
self-attention core (QK^T and weights V)          746,496      746,496  True
self-attention projections W_Q W_K W_V W_O     28,311,552   28,311,552  True
recurrent chain h U (n steps)                   7,077,888    7,077,888  True
recurrent input x W                             7,077,888    7,077,888  True
convolution, k = 3                             21,233,664   21,233,664  True
separable convolution, k = 3                    7,119,360    7,119,360  True
Table 1 terms: n^2 d = 373,248, n d^2 = 7,077,888, k n d^2 = 21,233,664, k n d + n d^2 = 7,119,360
```

Every row agrees to the last digit. So our formulas are exact counts for these layers. Table 1 says less: it gives only how the work grows, without constant factors. One of those factors is worth seeing. The attention core costs $$2 n^2 d = 746{,}496$$, not $$n^2 d = 373{,}248$$, because it has two products of that size: the scores and the mix. Big-O notation drops the 2.

The second lesson is the honest note about the projections, now in numbers. The four projections of attention cost 28,311,552 multiply-adds, the attention core only 746,496. For a short sentence, the projections are most of the cost of a real attention layer, and the $$n^2$$ term is small. A recurrent layer has the same kind of term, but only once: the input product $$x W$$, the row with 7,077,888.

Now add everything up. Our whole attention layer needs $$28{,}311{,}552 + 746{,}496 = 29{,}058{,}048$$ multiply-adds. Our simple recurrent layer needs $$2 \times 7{,}077{,}888 = 14{,}155{,}776$$. So for a short sentence, the whole attention layer does about twice the work. It can still be faster, because [almost none of its work has to wait](tr-waiting-steps-and-paths.md).

(The code multiplies `x` by `Wo` only to count that product. In a real layer, $$W^O$$ multiplies the output of the attention core.)

[![Terminal output of tx_part4b.py, the code walkthroughs of these pages](/img/papers/transformer/part4b-run.png)](/img/papers/transformer/part4b-run.png)

### Are real sentences short enough? {§4}

> [!PAPER] · §4
> [![The lines of Section 4 that end the sentence: the sequence length n is smaller than the representation dimensionality d, which is most often the case, with word-piece and byte-pair representations](/img/papers/transformer/p4-n-smaller-d.png)](/img/papers/transformer/p4-n-smaller-d.png)
>
> **What it says:** self-attention is faster "when the sequence length n is smaller than the representation dimensionality d, which is most often the case with sentence representations used by state-of-the-art models in machine translations, such as word-piece [38] and byte-pair [31] representations."
>
> **What it means:**
>
> This is the $$n / d$$ ratio in words. The claim depends on one fact about the data: real sentences are short compared to 512. Word-piece and byte-pair are two ways to cut text into tokens. Common words stay whole, and rare words break into pieces. So the number of tokens is a little larger than the number of words, but not by much.
>
> We can check the claim. The released translation model of these pages, Helsinki-NLP/opus-mt-en-de, has $$d = 512$$ like the base Transformer. Its tokenizer is SentencePiece, which also cuts rare words into pieces. It adds one token for the full stop and one for the end, so six words become eight tokens. We gave it six English sentences, from 5 to 32 words long.

> [!DEFINITION] Subword token (word-piece, byte-pair)
> A piece of text that the model treats as one unit. A tokenizer learns a vocabulary of frequent pieces from data. "dimensionality" becomes the two tokens "▁dimension" and "ality". The mark "▁" shows the start of a word.

The tokenizer gives these lengths:

```text
2. Real sentence lengths (Marian en-de tokenizer, d_model = 512)
  n =   8  words =  6  n/d = 0.016  The cat sat on the mat.
  n =   7  words =  5  n/d = 0.014  Attention is all you need.
  n =  13  words = 12  n/d = 0.025  The agreement on the European Economic Area was signed in Au...
  n =  23  words = 17  n/d = 0.045  Self-attention layers are faster than recurrent layers when ...
  n =  33  words = 26  n/d = 0.064  Learning long-range dependencies is a key challenge in many ...
  n =  39  words = 32  n/d = 0.076  The Transformer allows for significantly more parallelizatio...
  tokens of sentence 4: ▁Self - at tention ▁layers ▁are ▁faster ▁than ▁recurrent ▁layers ▁when ▁the ▁sequence ▁length ▁is ▁smaller ▁than ▁the ▁representation ▁dimension ality . </s>
```

Even the longest sentence, at 39 tokens, has $$n / d = 0.076$$. So by the terms of Table 1, attention does about 13 times less work here than a recurrent layer of the same width. With both products counted, it is about 6.6 times. Each count includes the end-of-sentence token `</s>`. These six sentences are our own choice, not the paper's test set. They show the order of size, not an average over a corpus.

> [!TIP] Try it yourself
> A text has 1,024 tokens and the vectors have 256 numbers. Which layer does less work by the terms of Table 1, and by how much?
>
> <details><summary>Show the answer</summary>
>
> The ratio is $$n/d = 1024/256 = 4$$. The recurrent layer does 4 times less work.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Three questions for every layer:** how much work, how many steps that must wait, and how long the path between two words.
> - **Self-attention costs about $$n^2 \cdot d$$, a recurrent layer $$n \cdot d^2$$.** The ratio is $$n/d$$: sentence length over vector size.
> - **For real sentences, the core of attention is the cheaper one.** Our six test sentences had 7 to 39 tokens, far below 512.
> - **The table does not show everything.** For 27 tokens, the projections of a real attention layer cost 28,311,552 multiply-adds, and its core only 746,496. The whole layer does about twice the work of our simple recurrent one.

## Check yourself

<details><summary>Where does <i>n</i><sup>2</sup> · <i>d</i> come from?</summary>

There are $$n \times n$$ pairs of words, and each pair needs a dot product of $$d$$ multiplications.

</details>

<details><summary>The sentence doubles in length. What happens to the two costs?</summary>

The cost of the attention core becomes four times larger. The cost of the recurrent layer doubles.

</details>

<details><summary>Why does PyTorch count 746,496 for the core, and not 373,248?</summary>

There are two products of that size: the scores and the mix. Big-O notation drops the 2.

</details>

**Next:** the work is only one part, so next we count [the steps that must wait and the path between two words](tr-waiting-steps-and-paths.md).

## The paper and the code

`tx_part4.py` prints the table. `tx_part4b.py` counts the work in code.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (NeurIPS 2017), §4 and Table 1 · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

<!--PAGE
slug: tr-waiting-steps-and-paths
title: "Waiting Steps and the Path Between Two Words"
description: "Two layers can do the same work and still take very different times, and a signal can get lost on a long way. We measure the chain of waiting steps, the clock and the gradient."
covers: "§4, Table 1 (columns 2 and 3)"
-->

Four runners in a relay need four turns, because each one waits for the baton. Four swimmers start together and need one. And a message that passes through fifty hands arrives in a worse state than one that is handed over directly.

These are the last two questions that the paper asks about a layer. How many steps must wait for an earlier step? And how many steps lie between two words that are far apart? We compare **self-attention**, where every word looks at every word, with a **recurrent** layer, which reads one word after the other. The [first question, the amount of work](part-4-why-self-attention.md), has its own page.

## The second column: steps that must wait {§4}

> [!PAPER] · §4
> [![The lines of Section 4 that say a self-attention layer connects all positions with a constant number of sequentially executed operations, a recurrent layer requires O(n), and self-attention is faster when the sequence](/img/papers/transformer/p4-constant.png)](/img/papers/transformer/p4-constant.png)
>
> **What it says:** "a self-attention layer connects all positions with a constant number of sequentially executed operations, whereas a recurrent layer requires $$O(n)$$ sequential operations." The next sentence, about sentences shorter than $$d$$, has [its own section on the page about work](part-4-why-self-attention.md#are-real-sentences-short-enough).
>
> **What it means:**
>
> Picture a relay race and a swimming race. In a relay, runner 2 cannot start before runner 1 hands over the baton. Four runners take four legs of time. In a swimming race, all swimmers start at the same moment. Eight swimmers take the time of one length.
>
> A recurrent layer is a relay: the memory after word $$t$$ needs the memory after word $$t-1$$. Self-attention is the swimming race. The scores of all $$n \times n$$ pairs are independent, so one large matrix product computes them all at once. That is why "sequential operations" is $$O(n)$$ for one and $$O(1)$$ for the other.

### Counting the waiting steps in code

We can measure this column too. PyTorch records every operation of a computation in a graph, to compute the gradients later. Each operation points to the operations whose results it used. The longest chain in that graph shows how many of these operations wait for each other. The exact number depends on how the layer is written. What matters is how it grows with $$n$$.

> [!DEFINITION] Autograd graph
> The record that PyTorch keeps of a computation: one node for each operation, with links to the operations that made its inputs. PyTorch walks it backwards to compute gradients. Its longest chain shows which steps must wait for each other.

```python
def graph_depth(t):
    """The longest chain of operations from the output back to the inputs, in PyTorch's autograd graph.
    Operations on one chain must run one after another; operations on different chains can run in parallel."""
    memo = {}

    def depth(node):
        if node is None:
            return 0
        if node not in memo:
            parents = [p for p, _ in node.next_functions]
            memo[node] = 1 + max([depth(p) for p in parents] or [0])
        return memo[node]
    return depth(t.grad_fn)

def self_attention_layer(x, Wq, Wk, Wv):
    """A whole self-attention layer (one head): the projections, then the core."""
    return attention_core(x @ Wq, x @ Wk, x @ Wv)                            # (n, d)

def recurrent_layer(x, W, U):
    """A whole recurrent layer: the input part x W for all positions at once, then the chain."""
    return recurrent_chain(x @ W, U)
```

The code uses `attention_core` and `recurrent_chain` from [the page about work](part-4-why-self-attention.md#counting-the-work-in-code). The attention layer here leaves out the output matrix $$W^O$$, which would add one more link. Long chains also need `sys.setrecursionlimit(10000)`.

We give the weights `requires_grad=True`, so that PyTorch records the graph. Then we measure both layers for four lengths:

```python
dd = 64
Aq, Ak, Av, Wr, Ur = (torch.randn(dd, dd, requires_grad=True) for _ in range(5))
for n2 in [4, 16, 64, 256]:
    xs = torch.randn(n2, dd)
    da = graph_depth(self_attention_layer(xs, Aq, Ak, Av))
    dr = graph_depth(recurrent_layer(xs, Wr, Ur))
```

```text
== 2. Sequential operations: longest chain in the autograd graph (d = 64)
     n  self-attention  recurrent
     4               7         20
    16               7         80
    64               7        320
   256               7       1280
```

For self-attention, the longest chain has 7 operations at every length: a few matrix products, the scale and the softmax. A longer sentence makes each product larger, but it does not add a link to the chain. The recurrent chain grows in step with $$n$$: 20 operations for 4 tokens, 1,280 for 256 tokens. This is the second column of Table 1, measured: $$O(1)$$ against $$O(n)$$.

The $$O(1)$$ means "does not grow", so a constant 7 fits it. Where we write 1 waiting step for attention, we count one round over all the words. A GPU can run the many multiplications inside one attention product at the same time. It cannot start step 2 of the recurrent chain before step 1 ends.

### Time on a real computer

Counting multiplications is one thing. Does a real computer agree? Our script times one self-attention step against one recurrent loop, both with $$d = 512$$. The attention step includes the three projections to queries, keys and values. The recurrent loop does its input projection for all words at once, then runs the chain of $$n$$ updates.

[![Terminal output of tx_part4.py with the work counts, sentence lengths, CPU timings, gradient sizes and layer counts](/img/papers/transformer/part4-run.png)](/img/papers/transformer/part4-run.png)

```text
3. Wall time on CPU (4 threads), d = 512, median of 7 runs, milliseconds
     n  self-attn  recurrent loop  steps attn  steps rnn
    16      0.059           0.156           1         16
    64      0.147           0.573           1         64
   256      0.578           2.449           1        256
  1024      4.568           8.970           1       1024
  4096     42.882          37.640           1       4096
```

At 16 tokens, attention takes 0.059 ms and the loop takes 0.156 ms. At 1,024 tokens, attention is still about two times faster. At 4,096 tokens, the $$n^2$$ term wins and attention becomes the slower one, as the arithmetic predicts.

Two limits apply to this test. It ran on a laptop CPU with 4 threads, in PyTorch, with random weights and one batch of one sentence. A GPU runs the large matrix products of attention much faster, and it can speed up each small step of the loop too. But the 4,096 steps must still run one after the other.

So the gap at short lengths can be larger on a GPU. [Another test of ours](tr-one-word-at-a-time.md#real-layers-on-a-laptop-gpu) ran on a laptop GPU, with other layers. There, attention was 1.9 to 3.8 times faster for 16 to 1,024 words.

## The path between two words {§4}

> [!PAPER] · §4
> [![The lines of Section 4 about long-range dependencies, with key challenge in many sequence transduction tasks and paths forward and backward signals have to traverse in the network highlighted](/img/papers/transformer/p4-long-range.png)](/img/papers/transformer/p4-long-range.png)
>
> **What it says:** "Learning long-range dependencies is a key challenge in many sequence transduction tasks." One key factor is "the length of the paths forward and backward signals have to traverse in the network".
>
> **What it means:**
>
> A long-range dependency is a link between two words far apart, like "keys ... are" in "The keys that the man left on the table are lost". The network must carry information along a path from one word to the other. The forward signal is the information itself, on its way to the output. The backward signal is the gradient, on its way back from the loss to the weights that must change.
>
> Both signals pass through every step of the path, and each step can weaken or blur them. So the paper measures a layer by the longest path it creates between two positions. It does not count the work along the path, only the number of steps.

> [!DEFINITION] Long-range dependency
> A link between two positions far apart in a sequence, where one affects the other. In "The keys that the man left on the table are lost", the verb "are" depends on "keys", eight words back.

The third column of Table 1 is about learning, not speed. The next figure draws the three layers for a sentence of 8 words. The bold lines show the shortest route from word 1 to the output at word 8.

{{FIG:p4_paths|The maximum path length of Table 1, drawn for 8 words. A recurrent layer passes word 1 through a chain of 7 memory updates. A dilated convolution with kernel 3 reaches it in 2 layers. Self-attention reaches it in 1 step.}}

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tf_path"></div><figcaption>The shortest way from word 1 to output 8, run by the orange ball. Count the steps in the three layers, and compare what happens when the text has 100 words.</figcaption></figure>

Why does a long path hurt? During training, the network learns from the gradient: a signal that says how much each input should change. In a recurrent layer, the gradient from word 8 to word 1 passes through 7 updates. Each update multiplies it by a matrix and by the slope of the tanh function. If these factors are a little smaller than 1, the product shrinks fast, like $$0.6^7 \approx 0.03$$.

> [!DEFINITION] Gradient
> For each number in the network, how much the loss changes when that number changes a little. Training uses it to change the weights. Here we ask a different question: how much does the last output change when one input word changes a little? We add up the 64 numbers of that output and take the gradient of the sum for each input.

We measured this. Our script builds a recurrent network with tanh and a single self-attention layer, both with random weights. Each has vectors of 64 numbers and reads 50 positions. We compute the size of the gradient of the last output with respect to each input, and take the mean of 20 random networks.

```text
4. Gradient norm |d out_last / d x_i| (random weights, d = 64, n = 50), mean of 20 seeds
 input i  distance          RNN    self-attn
       1        49     1.55e-09     2.97e-01
      10        40     7.31e-08     2.76e-01
      20        30     5.23e-06     2.13e-01
      30        20     6.06e-04     1.77e-01
      40        10     4.66e-02     2.14e-01
      45         5     5.58e-01     3.11e-01
      49         1     3.33e+00     1.99e-01
      50         0     5.02e+00     1.87e+00
```

{{FIG:p4_grad|How strongly the last output depends on each input, against the distance between them (log scale). In the recurrent network the gradient falls by about 10 to the power 9 over 49 positions. In one self-attention layer it stays between 0.097 and 0.468 at every distance above 0, with no steady fall. Random weights, 64 numbers per vector, mean of 20 networks.}}

The numbers tell the story of the third column. In the recurrent network, the first word has a gradient of $$1.55 \times 10^{-9}$$, about three billion times smaller than the last word. A change of that word hardly reaches the last output, and a learning signal on the same path would be just as weak. In the attention layer, the first word gets 0.297 and the 49th word gets 0.199. Distance hardly matters.

This test has limits too. The weights are random, not trained. A trained LSTM keeps gradients much better than our plain tanh network, because its gates were designed for this problem. And the input at distance 0 is larger in attention because it also feeds the query of the last position. The test shows the shape of the effect, not the size it has in a real trained model.

### The path length in code

The figure draws the paths for 8 words. Code can count them for any length. The idea is to describe one layer by a table of links. Entry $$(i, j)$$ is True if output $$i$$ reads input $$j$$ directly. A stack of layers is the product of their tables, with True and False in place of numbers. We stack layers until the last output depends on the first input.

```python
def window_links(n, offsets):
    """links[i, j] = True if output i of one layer reads input j directly, for j = i + offset.
    A one-sided kernel of width 3 has offsets (0, -1, -2); dilated by 3 it has (0, -3, -6)."""
    links = torch.zeros(n, n, dtype=torch.bool)
    for i in range(n):
        for o in offsets:
            if 0 <= i + o < n:
                links[i, i + o] = True
    return links

def layers_to_connect(n, layer_links):
    """Stack layers until the last output depends on the first input; return how many layers that takes.
    layer_links(L) gives the links of layer L. The dependency of a stack is the boolean product of its layers."""
    reach = torch.eye(n, dtype=torch.bool)           # before any layer, each position depends only on itself
    for L in range(1, 10 * n):
        reach = (layer_links(L).int() @ reach.int()) > 0
        if reach[n - 1, 0]:                          # output n now depends on input 1
            return L
    return None

def recurrent_path(n):
    """x_1 enters the memory at h_1. To reach the output z_n = h_n, it must pass h_1 -> h_2 -> ... -> h_n."""
    t, hops = 1, 0                        # x_1 is now inside h_1
    while t < n:
        t += 1                            # one recurrent step: h_t is computed from h_(t-1)
        hops += 1
    return hops
```

Each layer type is one table of links. Self-attention links every pair. A convolution with kernel 3 links each output to its own position and the two before it. A dilated convolution spreads the same three links further apart in each layer: 1, 3 and 9 positions. Restricted attention links each output to the $$r$$ inputs centred on it.

```python
k = 3
for n2 in [8, 27, 64, 100]:
    full = torch.ones(n2, n2, dtype=torch.bool)
    p_attn = layers_to_connect(n2, lambda L: full)                                       # every query sees every key
    p_conv = layers_to_connect(n2, lambda L: window_links(n2, [0, -1, -2]))               # kernel 3, contiguous
    p_dil = layers_to_connect(n2, lambda L: window_links(n2, [0, -k ** (L - 1), -2 * k ** (L - 1)]))   # dilation 1, 3, 9, ...
    p_loc = layers_to_connect(n2, lambda L: window_links(n2, range(-2, 3)))               # window of r = 5, centred
    p_loc17 = layers_to_connect(n2, lambda L: window_links(n2, range(-8, 9)))             # window of r = 17, centred
    p_rnn = recurrent_path(n2)
```

```text
    n  self-attn  recurrent  conv k=3  dilated k=3  restricted r=5  r=17
    8          1          7         4            2               4     1
   27          1         26        13            3              13     4
   64          1         63        32            4              32     8
  100          1         99        50            5              50    13
```

Read the row for $$n = 27$$. Self-attention needs 1 layer, the recurrent layer 26 steps, the contiguous convolution 13 layers and the dilated convolution 3. These are the counts of Table 1: $$O(1)$$, $$O(n)$$, $$O(n/k)$$ and $$O(\log_k n)$$. The last two columns are restricted attention. With a window of 5, it needs 13 layers, because each layer reaches only 2 positions further. A window of 17 reaches 8 positions per layer and needs 4: the $$O(n/r)$$ of the last row of Table 1.

Our convolutions are one-sided: each output looks only at its own position and earlier ones. The decoder of ByteNet, reference [18] of the paper, works this way. Their reach matches the $$\log_k(n)$$ of the paper exactly. A centred kernel reaches as many positions, but half of them on each side. So from the first word to the last, it moves only 1 position per layer. Then 27 tokens would take 26 layers in place of 13.

> [!TIP] Try it yourself
> A centred window of 9 words slides over a text of 41 words. How many layers does it take to connect the first word with the last one?
>
> <details><summary>Show the answer</summary>
>
> The window reaches 4 places to each side. The distance is 40, so it takes $$40 / 4 = 10$$ layers.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **A recurrent layer has a chain as long as the sentence.** In our count it grew from 20 to 1,280 operations. For attention it stayed at 7.
> - **On our CPU, attention was faster up to 1,024 tokens.** At 4,096 the $$n^2$$ work made it the slower one.
> - **The path from any word to any other is one step** with attention. In a recurrent layer, the longest one is $$n - 1$$ steps.
> - **Long paths weaken the learning signal.** Over 49 positions it fell to $$1.55 \times 10^{-9}$$ in our recurrent network, and was still 0.297 with attention.

## Check yourself

<details><summary>More processors make one of the two layers faster. Which one, and why?</summary>

Attention. Its many products do not depend on each other. In a recurrent layer, each step still waits for the one before.

</details>

<details><summary>What does "path length" count, and what does it not count?</summary>

It counts the steps between two words. It does not count the work along the way.

</details>

<details><summary>Why do our gradient numbers not prove that LSTMs fail?</summary>

We measured a plain network with random weights. The gates of an LSTM were made to keep the signal.

</details>

**Next:** two rivals are left: [a smaller window, and convolutions](tr-long-texts-and-convolutions.md).

## The paper and the code

`tx_part4.py` measures the time and the gradients. `tx_part4b.py` counts the chains and the paths.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §4 · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

<!--PAGE
slug: tr-long-texts-and-convolutions
title: "Long Texts, Small Windows and Convolutions"
description: "Attention gets expensive for long texts. A small window makes it cheap again and the way longer. Convolutions make the same trade. Then we score all the layers."
covers: "§4, Table 1 (rows 3 and 4)"
-->

At a dinner for eight, everyone can talk with everyone. At a wedding for two hundred, you talk with the people near you, and news from the far table reaches you through others.

[Attention](part-3-attention.md) lets every word talk with every word, and its work grows with the square of the length. For a sentence this is fine. For a book it is not. 

This page looks at two ways to talk only with neighbours. One is attention with a small window. The other is the **convolution**, which slides a small window of learned weights along the text. What do they save, and what do they cost?

## When sentences get long {§4}

> [!PAPER] · §4
> [![The lines of Section 4 about restricting self-attention to a neighborhood of size r, which would increase the maximum path length to O(n/r)](/img/papers/transformer/p4-restricted.png)](/img/papers/transformer/p4-restricted.png)
>
> **What it says:** "To improve computational performance for tasks involving very long sequences, self-attention could be restricted to considering only a neighborhood of size r ... This would increase the maximum path length to $$O(n/r)$$. We plan to investigate this approach further in future work."
>
> **What it means:**
>
> The authors saw the weak point in their own table. The $$n^2$$ term is harmless for sentences but grows fast for whole documents. Their fix is a window. Each word looks only at the $$r$$ words around it, so the cost falls from $$n^2 \cdot d$$ to $$r \cdot n \cdot d$$.
>
> The price is the path. Word 1 can no longer see word 1,000 in one step. The signal must hop from window to window, about $$n / r$$ hops. With $$n = 8{,}192$$ and $$r = 16$$, the core cost falls from about 34 billion to about 67 million multiplications, 512 times less. But the longest path grows from 1 to hundreds of hops.
>
> How many? The formula $$n/r$$ gives 512. With a window centred on the word, each hop moves only about $$r/2 = 8$$ places, so it is about 1,024. Big-O notation hides this factor of 2.
>
> Many later models for long text compute only chosen pairs of words, which is called sparse attention. Some, such as Longformer, add a few global tokens that see every word. One layer carries news into a global token, and the next carries it to any other word, so paths stay short. The trade-off in this one sentence is the same trade-off they all balance.

### Restricted attention in code

The window is one more mask, like [the decoder mask](tr-three-uses-of-attention.md#the-mask-no-looking-ahead). Query $$i$$ may look at key $$j$$ only if the two are at most $$\lfloor r/2 \rfloor$$ positions apart. Here is the mask for 10 tokens and a window of $$r = 5$$, built with two loops:

```python
n2, r = 10, 5
half = r // 2
local = torch.zeros(n2, n2, dtype=torch.bool)
for i in range(n2):
    for j in range(n2):
        local[i, j] = abs(i - j) <= half        # key j is inside the window of query i
```

```text
window mask (1 = may look):
   1 1 1 0 0 0 0 0 0 0
   1 1 1 1 0 0 0 0 0 0
   1 1 1 1 1 0 0 0 0 0
   0 1 1 1 1 1 0 0 0 0
   0 0 1 1 1 1 1 0 0 0
   0 0 0 1 1 1 1 1 0 0
   0 0 0 0 1 1 1 1 1 0
   0 0 0 0 0 1 1 1 1 1
   0 0 0 0 0 0 1 1 1 1
   0 0 0 0 0 0 0 1 1 1
allowed pairs: 44 of 100 (at most r = 5 per row)
```

The mask is a band along the diagonal. Each row has at most 5 ones. The rows at the two ends have fewer, because their window runs past the end of the sentence. Our attention function with this mask gives the same output as the library with the same mask. Our code needs an odd width, so that the window has a centre.

```python
def masked_attention(q, k, v, mask):
    """Equation 1 with a mask: computes all n x n scores, then hides the ones outside the window."""
    scores = q @ k.T / math.sqrt(q.shape[-1])
    scores = scores.masked_fill(~mask, float('-inf'))
    return torch.softmax(scores, dim=-1) @ v
```

There is a catch. The masked version still computes all $$n \times n$$ scores, and then throws most of them away. It saves no work at all. To get the $$r \cdot n \cdot d$$ of Table 1, the code must compute only the scores inside the window. `banded_attention` does that. For each query, it cuts out the $$r$$ keys and values of its window with `unfold`, and computes $$r$$ dot products.

```python
def banded_attention(q, k, v, r):
    """The same result, but each query computes only its r scores: n * r work in place of n * n."""
    n, d = q.shape
    half = r // 2
    kp = F.pad(k, (0, 0, half, half))                # (n + 2 half, d): zero rows before the start and after the end
    vp = F.pad(v, (0, 0, half, half))
    k_win = kp.unfold(0, r, 1)                       # (n, d, r): for query i, the keys i - half ... i + half
    v_win = vp.unfold(0, r, 1)                       # (n, d, r)
    scores = (q.unsqueeze(1) @ k_win).squeeze(1) / math.sqrt(d)    # (n, r): r dot products per query
    pos = torch.arange(n).unsqueeze(1) + torch.arange(r) - half      # (n, r): the real position of each window slot
    scores = scores.masked_fill((pos < 0) | (pos >= n), float('-inf'))   # slots outside the sentence are padding
    w = torch.softmax(scores, dim=-1)                # (n, r)
    return (v_win @ w.unsqueeze(2)).squeeze(2)       # (n, d): mix the r values of each window

q, kk, v = torch.randn(n2, 16), torch.randn(n2, 16), torch.randn(n2, 16)
o_mask = masked_attention(q, kk, v, local)
o_lib = F.scaled_dot_product_attention(q, kk, v, attn_mask=local)
o_band = banded_attention(q, kk, v, r)
d_lib = (o_mask - o_lib).abs().max().item()       # Method 1 (our mask) against Method 2 (the library)
d_band = (o_band - o_mask).abs().max().item()     # the banded version against the masked one
```

```text
masked (ours) vs F.scaled_dot_product_attention(attn_mask): max abs difference 0.0e+00
banded (n * r scores) vs masked (n * n scores):              max abs difference 1.2e-07
```

{{FIG:p4_local|Restricted self-attention for 10 tokens and a window of 5. Left: the mask, a band of 44 allowed pairs in a table of 100. Right: the same band stored as 10 rows of 5 slots, so that only the scores inside the window are computed. The number in each slot is the position of its key; empty slots at the two ends are padding. So 50 slots hold 44 real pairs.}}

The banded version matches the masked one to $$1.2 \times 10^{-7}$$, and the masked one matches the library exactly. Now count the work. We ran both versions under the FLOP counter, with $$d = 64$$ and a window of 17:

```python
d3, r3 = 64, 17
for n3 in [256, 1024, 4096]:
    q, kk, v = torch.randn(n3, d3), torch.randn(n3, d3), torch.randn(n3, d3)
    mask = (torch.arange(n3).unsqueeze(1) - torch.arange(n3)).abs() <= r3 // 2
    fm = flops(masked_attention, q, kk, v, mask)
    fb = flops(banded_attention, q, kk, v, r3)               # window of 17: 8 on each side and the centre
```

```text
FLOPs of the two versions, d = 64, r = 17 (FlopCounterMode, matrix products only)
     n   masked n x n  banded n x r  ratio
   256     16,777,216     1,114,112     15
  1024    268,435,456     4,456,448     60
  4096  4,294,967,296    17,825,792    241
```

At 256 tokens, the band does 15 times less work than the full table. At 4,096 tokens, it does 241 times less, and the gap keeps growing with $$n$$. That is the gain the authors had in mind. The price is the path: [our table of paths](tr-waiting-steps-and-paths.md#the-path-length-in-code) shows that a window of 17 needs 13 layers to connect 100 tokens.

## Why not convolutions? {§4}

> [!PAPER] · §4
> [![The paragraph of Section 4 on convolutional layers: a kernel of width k does not connect all pairs, a stack of O(n/k) layers or O(log_k(n)) dilated layers is needed, convolutions cost k times more than recurrent layers, and separable convolutions cost the same as self-attention plus a feed-forward layer](/img/papers/transformer/p4-conv.png)](/img/papers/transformer/p4-conv.png)
>
> **What it says:** "A single convolutional layer with kernel width k < n does not connect all pairs of input and output positions. Doing so requires a stack of $$O(n/k)$$ convolutional layers in the case of contiguous kernels, or $$O(\log_k(n))$$ in the case of dilated convolutions." They are "more expensive than recurrent layers, by a factor of k". Even a separable convolution with $$k = n$$ costs the same as "the combination of a self-attention layer and a point-wise feed-forward layer, the approach we take in our model."
>
> **What it means:**
>
> A convolution is a small window that slides along the sentence. With kernel width $$k = 3$$, each output sees three words. They can be the word and one on each side (centred), or the word and the two before it (one-sided). To see further, you stack layers: two layers see 5 words, three layers see 7. Each layer adds $$k - 1 = 2$$ words of reach.
>
> A dilated convolution spreads its window out: layer 1 looks at neighbours, layer 2 at positions 3 apart, layer 3 at positions 9 apart. Then the reach grows as $$k^L$$, much faster.
>
> The cost is $$k$$ times the recurrent cost, because each output mixes $$k$$ input vectors with a $$d \times d$$ matrix each. ConvS2S and ByteNet, [two earlier translation models](tr-the-models-that-came-closest.md), paid this cost to get rid of the waiting steps of recurrence. Self-attention removes the waiting steps too, and also makes the path short.
>
> The last two sentences, about separable convolutions, get their own box further down.

> [!DEFINITION] Dilated convolution
> A convolution whose window has gaps. With kernel 3 and dilation 3, a centred window looks at positions $$t - 3$$, $$t$$ and $$t + 3$$. A one-sided window looks at $$t$$, $$t - 3$$ and $$t - 6$$. Stacking layers with dilations 1, 3, 9, ... lets $$L$$ layers see $$3^L$$ positions.

Our script counts the layers that a one-sided kernel of width 3 needs to connect the first and the last word:

```text
5. Layers needed to connect position 1 and position n (kernel k = 3)
  n =   10: contiguous    5 layers, dilated  3 layers, self-attention 1 layer, RNN 9 steps
  n =   27: contiguous   13 layers, dilated  3 layers, self-attention 1 layer, RNN 26 steps
  n =  100: contiguous   50 layers, dilated  5 layers, self-attention 1 layer, RNN 99 steps
  n =  512: contiguous  256 layers, dilated  6 layers, self-attention 1 layer, RNN 511 steps
```

The formulas behind the counts: $$L$$ contiguous layers reach $$1 + L(k-1)$$ positions, and $$L$$ dilated layers reach $$k^L$$. For $$n = 27$$, contiguous layers need $$\lceil 26 / 2 \rceil = 13$$, and dilated layers need $$\log_3 27 = 3$$, because $$3^3 = 27$$. Self-attention needs 1 layer for every $$n$$.

> [!PAPER] · §4
> [![The lines of Section 4 on stacking convolutions, with O(n/k) convolutional layers in the case of contiguous kernels, O(logk(n)) in the case of dilated convolutions and increasing the length of the longest paths highlighted](/img/papers/transformer/p4-dilated.png)](/img/papers/transformer/p4-dilated.png)
>
> **What it says:** connecting all positions "requires a stack of $$O(n/k)$$ convolutional layers in the case of contiguous kernels, or $$O(\log_k(n))$$ in the case of dilated convolutions [18], increasing the length of the longest paths between any two positions in the network."
>
> **What it means:**
>
> The key words are at the end: "increasing the length of the longest paths". A stack of convolutions does connect word 1 and word 27 in the end. But the connection runs through every layer of the stack, so the path is as long as the stack. Dilation makes the stack short, but its height still grows with $$n$$.
>
> Reference [18] is ByteNet, a translation model built from dilated convolutions. The gaps in its windows double from layer to layer: 1, 2, 4, 8, 16. Then the cycle starts again. The logarithm is for gaps that keep growing without a limit, as in our example with 1, 3, 9.

Multiplying [tables of links](tr-waiting-steps-and-paths.md#the-path-length-in-code) is one method to count these layers. A second method uses real layers. We build a stack of random one-sided convolutions and ask autograd whether the last output depends on the first input. A gradient that is not 0 proves a path. A gradient of 0 alone does not prove that there is none, so we read it together with the tables of links.

```python
def conv_stack_grad(n, L, dilated=False):
    """Method 2: a real stack of L random one-sided Conv1d layers (kernel 3). Is d out_n / d x_1 zero?"""
    g = torch.Generator().manual_seed(L)
    x = torch.randn(1, 8, n, generator=g, requires_grad=True)         # 8 channels, n positions
    h = x
    for l in range(L):
        dil = 3 ** l if dilated else 1
        w = torch.randn(8, 8, 3, generator=g)
        h = F.pad(h, (2 * dil, 0))                                     # pad on the left only: output t reads t, t - dil, t - 2 dil
        h = torch.tanh(F.conv1d(h, w, dilation=dil))
    h[0, :, n - 1].sum().backward()                                    # the last output ...
    return x.grad[0, :, 0].abs().sum().item()                          # ... and its gradient at the first input

for L, dil in [(12, False), (13, False), (2, True), (3, True)]:
    gsum = conv_stack_grad(27, L, dil)
```

```text
Method 2: real stacks of random Conv1d layers, n = 27, |d out_27 / d x_1|
  contiguous 12 layers: 0.000e+00  (not connected)
  contiguous 13 layers: 7.305e-05  (connected)
  dilated     2 layers: 0.000e+00  (not connected)
  dilated     3 layers: 3.317e-02  (connected)
```

With 12 contiguous layers, the gradient is exactly 0. The formula agrees: 12 layers reach only 25 positions, so word 1 is out of reach. With 13 layers, a path appears. The dilated stack connects in 3 layers and not in 2. Both methods give the counts of the formulas.

> [!PAPER] · §4
> [![The lines of Section 4 on separable convolutions, with decrease the complexity considerably, Even with k = n, and equal to the combination of a self-attention layer and a point-wise feed-forward layer highlighted](/img/papers/transformer/p4-separable.png)](/img/papers/transformer/p4-separable.png)
>
> **What it says:** "Separable convolutions [6], however, decrease the complexity considerably, to $$O(k \cdot n \cdot d + n \cdot d^2)$$. Even with $$k = n$$, however, the complexity of a separable convolution is equal to the combination of a self-attention layer and a point-wise feed-forward layer, the approach we take in our model."
>
> **What it means:**
>
> This is a neat argument. A separable convolution splits the work into a cheap per-channel window and a $$d \times d$$ mix. With a window as wide as the whole sentence, its cost equals one attention layer plus one feed-forward layer. That pair is the content of one Transformer block. So the Transformer reaches the full sentence, and its cost grows no faster than that of this cheaper kind of convolution.
>
> "Equal" is a statement about growth, in Big-O notation. The real numbers differ: the feed-forward network of the paper widens each vector from 512 to 2048 numbers and brings it back. That is $$2 \times 512 \times 2048 = 8 \cdot 512^2$$ for each word. So it costs $$8 \cdot n \cdot d^2$$ multiply-adds, not $$n \cdot d^2$$.
>
> [Our count in code](part-4-why-self-attention.md#counting-the-work-in-code) has a row for it. With $$k = 3$$ and 27 tokens, the separable convolution needs 7,119,360 multiply-adds, against 21,233,664 for the ordinary one. The FLOP counter agrees on both.

With $$k = n$$, the term $$k \cdot n \cdot d$$ becomes $$n^2 \cdot d$$, the cost of self-attention, and $$n \cdot d^2$$ is the cost of a point-wise feed-forward layer. So both grow in the same way, and both have a path of length 1.

## A side benefit: we can look inside {§4}

> [!PAPER] · §4
> [![The paragraph of Section 4 that says self-attention could yield more interpretable models, and that individual attention heads learn different tasks related to the syntactic and semantic structure of sentences](/img/papers/transformer/p4-interpret.png)](/img/papers/transformer/p4-interpret.png)
>
> **What it says:** "As side benefit, self-attention could yield more interpretable models." The authors inspect attention distributions and find that "individual attention heads clearly learn to perform different tasks, many appear to exhibit behavior related to the syntactic and semantic structure of the sentences."
>
> **What it means:**
>
> In a recurrent network, the memory is one vector of 512 numbers that mixes everything read so far. It is hard to say which earlier word caused what. In attention, each head writes down an explicit table: for this word, how much weight on each other word. We can print that table and read it.
>
> The paper shows such tables in its appendix, with heads that link a pronoun to its noun, and [we look at them](tr-inside-the-heads.md). Be careful with the word "could". An attention weight shows where a head looked, not always why the model gave its answer. Later research found that attention maps are a useful clue, but not a full explanation.

## The three wishes, scored

Put the three measures side by side for a typical sentence of 27 tokens and $$d = 512$$:

| layer | work (Table 1 term) | waiting steps | longest path |
|---|---:|---:|---:|
| self-attention | 373,248 | 1 | 1 |
| recurrent | 7,077,888 | 27 | 26 |
| convolution, $$k = 3$$, contiguous | 21,233,664 | 1 | 13 layers |
| convolution, $$k = 3$$, dilated | 21,233,664 | 1 | 3 layers |
| attention with a window of $$r = 17$$ | 235,008 | 1 | 4 layers |

{{FIG:sk4_score|In short: the first four rows of the table with rounded numbers. M means million multiplications, and the last column for convolution counts layers.}}

For this sentence, the recurrent layer and the convolutions do not beat self-attention in any column. The convolutions tie with it on the waiting steps. Attention with a window needs less work, but its path is longer. That is the whole argument of Section 4.

It has two limits. These are the terms of Table 1, and [with its projections a whole attention layer does more work](part-4-why-self-attention.md#counting-the-work-in-code) than a simple recurrent one. And for very long inputs, the $$n^2$$ cost returns, as the authors say.

> [!TIP] Try it yourself
> A dilated stack with $$k = 3$$ must connect 200 tokens. How many layers does it need? How many does a contiguous stack need?
>
> <details><summary>Show the answer</summary>
>
> $$3^4 = 81$$ is too short and $$3^5 = 243$$ is enough, so 5 layers. The contiguous stack needs $$\lceil 199/2 \rceil = 100$$.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **A window of $$r$$ words cuts the work** from $$n^2 \cdot d$$ to $$r \cdot n \cdot d$$, but the path grows like $$n/r$$.
> - **A mask alone saves nothing.** Code must compute only the scores inside the window. Ours then did 241 times less work at 4,096 tokens.
> - **One-sided convolutions of width 3** need 13 layers to connect 27 tokens, or 3 layers with growing gaps.
> - **For a normal sentence, recurrent layers and convolutions do not beat self-attention** on any of the three measures of Table 1. For very long texts, its work becomes the problem.

## Check yourself

<details><summary>Why does masking not make attention cheaper?</summary>

The code still computes all the scores and then hides most of them.

</details>

<details><summary>What does a separable convolution separate?</summary>

The sliding window and the mix of the channels. Each channel has its own small window, and then one matrix mixes them.

</details>

<details><summary>Can you read from an attention table why the model gave an answer?</summary>

Not for certain. The table shows where a head looked. That is a clue, not a full explanation.

</details>

**Next:** the machine is complete, and now [it must learn](part-5-training.md).

## The paper and the code

`tx_part4b.py` holds both versions of the window and the stacks of convolutions.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §4 · [ByteNet](https://arxiv.org/abs/1610.10099) · [ConvS2S](https://arxiv.org/abs/1705.03122) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)
